"""First-step rules on mHC graphs (sinkhorn, hyper_residual, mixes of copied streams) against the shipped execution.

Predictions come from the rules (`step_constants`; a normalisation of per-use gates conditioned on their latent,
`latent`); measurements from `validate.measure_first_step` (float64, the shipped `GraphModel` and `EngineOptimizer`) at
hashed seeds. The budget per parameter is `BUDGET` (Adam / Muon 15%, SGD 25%) plus two measured standard errors.
Structural zeros use `ZERO`. Other nonzero gains below the amplitude resolution `PREDICTED_ZERO` are unresolved
when both readings are below it.
"""
import dataclasses
import functools
import importlib
import math
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.integrate import quad
from scipy.special import expit, hyp2f1

from tensor_engine import ADAM, MUON, SGD, Graph, derive_for, parameterize
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.along import Along, of_second, summand_projections
from tensor_engine.errors import FirstStepRefused
from tensor_engine.exponents import ONE
from tensor_engine.init_law import InitLaw
from tensor_engine import latent as latent_module, measurable, provenance
from tensor_engine.primitives import mix as mix_module
from tensor_engine.latent import (GROUP, LATENT_QUADRATURE, LATENT_ROUNDING, PREDICTED_ZERO, TOLERANCE, Latent,
                                  mixed_law, valued)
from tensor_engine.lost import Lost, Projection, directed, mapped
from tensor_engine.model_zoo.models import multi_stream, parallel_block
from tensor_engine.parameterization import Rule, Status
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.primitives.sinkhorn import SAMPLES, ExecutedLaw
from tensor_engine.step_constants import (GAUSSIAN_ROWS, LOSS_HIT_UNIFORM, LOST_DIRECTIONS_DROPPED,
                                          POPULATION_NEGLIGIBLE_RADIAL, SCALED_ROWS, Column, GradientLaw, PointMass,
                                          SharedScale, Stat, StepContext, _Entry, _total, dense_columns, step_constants)
from tensor_engine.torch_model import GraphModel, Shape, loss_fn
from tensor_engine.torch_ops import Context, act, sinkhorn
from tensor_engine.use_kernels import Coherence, Uses
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of, measure_first_step
from tests.step_constants_cases import hashed_seeds

BASE = {"vocab": 64, "d": 32, "n": 4, "d_ff": 64, "half": 16, "joined": 64}
BATCH, SEQ, SEEDS, SEED_BLOCK = 2, 4, 48, 5
# the model error of the stated first-step readings (`step_constants`: 15% for sign and spectral gains; SGD's gain is the
# energy, twice the sign gain's relative error, so 25%), plus two measured standard errors
BUDGET = {"adam": 0.15, "sgd": 0.25, "muon": 0.15}
ZERO = 1e-9
OPTIMIZERS = {"adam": ADAM, "sgd": SGD, "muon": MUON}
step_constants_module = importlib.import_module("tensor_engine.step_constants")


def _bias_before_norm():
    """A read of copies, then a bias of nonzero init, then a norm: the read's gradient is not orthogonal to it."""
    g = Graph()
    vocab, d, n, x = _copies(g)
    gate = g.act(g.linear(g.norm(x, "xh", gain=False), (n,), "W_pre"), "sigmoid", name="A")
    read = g.bias(g.mix(gate, x, n, "read"), "rb", zero_init=False)
    g.loss(g.linear(g.norm(read, "ln", gain=False), vocab, "head"))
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
    g.loss(g.linear(g.norm(o, "lnf", gain=False), vocab, "head"))
    return g


def _offset_act():
    """A shifted pre-activation: an activation's input with a derived nonzero mean."""
    g = Graph()
    i, h, o = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    z = g.offset(g.linear(g.input("x", i, encoding="dense"), h, "W1"), "sh", value=1.0)
    g.loss(g.linear(g.act(z, "tanh", name="a"), o, "W2"))
    return g


def _shifted_read(shift, values="sigmoid"):
    """Copies of an activation (a derived nonzero mean) read by a gate, shifted, then normalised: the read is one
    summand of the shifted tensor, whose cosine with it carries the means' cross term."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    v = g.expand(g.act(g.linear(g.input("tokens", vocab), d, "embed"), values, name="v"), (n, d), "copies", new=(0,))
    gate = g.act(g.bias(g.linear(g.norm(v, "vh", gain=False), (n,), "W_pre"), "S_pre"), "sigmoid", name="A")
    g.loss(g.linear(g.norm(g.offset(g.mix(gate, v, n, "read"), "shift", value=shift), "ln", gain=False), vocab,
                    "head"))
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
            z.producer.param.init_constant = gain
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
    g.loss(g.linear(g.norm(write, "ny", gain=False, over=write.dims if whole else (d,)), vocab, "head"))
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
    g.loss(g.linear(g.norm(g.act(g.mix(gate, v, n, "read"), fn, name="post"), "ln", gain=False), vocab, "head"))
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
    g.loss(g.linear(g.norm(total, "ln", gain=False), vocab, "head"))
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
    g.loss(g.linear(g.norm(g.add(g.add(a, first, "a1"), second, "a2"), "ln", gain=False), vocab, "head"))
    return g


def _zero_mean_read(gate_fn=None):
    """Copies read by zero-mean gates (a linear of their norm, bare or through tanh), normalised: the read's per-use
    mean square is S^2 |v|^2 with S the gates' sum, one square whose law reaches 0."""
    g = Graph()
    vocab, d, n, x = _copies(g)
    gate = g.linear(g.norm(x, "xh", gain=False), (n,), "W_pre")
    if gate_fn is not None:
        gate = g.act(gate, gate_fn, name="A")
    g.loss(g.linear(g.norm(g.mix(gate, x, n, "read"), "ln", gain=False), vocab, "head"))
    return g


def _mixed_biased_written(**sinkhorn):
    """A biased Sinkhorn mix and a fresh gated write, normalised together."""
    g = Graph()
    vocab, d, n, x = _copies(g)
    d_ff = g.dim("d_ff", width=1)
    xh = g.norm(x, "xh", gain=False)
    mixed = g.bias(g.mix(g.sinkhorn(g.bias(g.linear(xh, (n, n), "W_res"), "S_res"), n, n, "B", **sinkhorn), x, n, "mixed"), "yb",
                   zero_init=False)
    gate = g.act(g.bias(g.linear(xh, (n,), "W_post"), "S_post"), "sigmoid", name="C")
    read = g.norm(g.mix(g.act(g.linear(xh, (n,), "W_pre"), "sigmoid", name="A"), x, n, "rd"), "l0")
    branch = g.linear(g.act(g.linear(read, d_ff, "W_up"), "relu", name="act"), d, "W_down")
    write = g.mul(g.expand(gate, (n, d), "Cx", new=(1,)), g.expand(branch, (n, d), "bx", new=(0,)), "write")
    g.loss(g.linear(g.norm(g.add(mixed, write, "X1"), "ny", gain=False, over=(n, d)), vocab, "head"))
    return g


def _gated_experts():
    """Sigmoid gates weighing independent experts (a linear onto (n, d)), normalised: values independent along the
    summed axis, read by the mix's own rule (not `mixed_stream`)."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    e = g.linear(g.input("tokens", vocab), d, "embed")
    gates = g.act(g.bias(g.linear(e, (n,), "W_r"), "S_r"), "sigmoid", name="A")
    g.loss(g.linear(g.norm(g.mix(gates, g.linear(e, (n, d), "W_e"), n, "mixed"), "ln", gain=False), vocab, "head"))
    return g


def _mixed_copies(sinkhorn=True):
    """Copies mixed by a Sinkhorn (or a sigmoid) of their norm, read out over the streams and features (no normalisation
    of the mix): the logits' cotangent is constant along the sources, which the Sinkhorn annihilates."""
    g = Graph()
    vocab, d, n, x = _copies(g)
    logits = g.bias(g.linear(g.norm(x, "xh", gain=False), (n, n), "W_res"), "S_res")
    mixing = g.sinkhorn(logits, n, n, "B") if sinkhorn else g.act(logits, "sigmoid", name="B")
    g.loss(g.linear(g.mix(mixing, x, n, "mixed"), vocab, "head"))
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
    g.loss(g.linear(y, vocab, "head"))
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
    g.loss(g.linear(g.norm(write, "ny", gain=False, over=write.dims), vocab, "head"))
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
    g.loss(g.linear(g.norm(write, "ny", gain=False, over=write.dims), vocab, "head"))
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
    g.loss(g.linear(g.norm(g.mix(A, X, n, "read"), "ln", gain=False, eps=eps), vocab, "head"))
    return g


def _scaled_copies():
    """Copies mixed by a one-iteration Sinkhorn of their norm (eps 1e-2): rows not summing to 1 make X_j = r_j x,
    collapsed by sigmoid gates of their norm and normalised at eps=0, so W_res / S_res have exactly no gain."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    x = g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies", new=(0,))
    logits = g.bias(g.linear(g.norm(x, "xh", gain=False), (n, n), "W_res"), "S_res")
    X = g.mix(g.sinkhorn(logits, n, n, "B", iters=1, eps=1e-2), x, n, "mixed")
    pre = g.act(g.bias(g.linear(g.norm(X, "xf", gain=False, eps=0.0), (n,), "W_head_pre"), "S_head_pre"), "sigmoid",
                name="head_pre")
    g.loss(g.linear(g.norm(g.mix(pre, X, n, "collapse"), "ln_f", eps=0.0), vocab, "head"))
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
    g.loss(g.scale(logits, ONE, name="cap", base_factor=2.0))
    return g


GQA_BASE = {"vocab": 32, "d": 32, "heads": 4, "kv": 2, "hd": 8}
CASES = {
    "multi_stream": (lambda: multi_stream(blocks=2), BASE, {}),
    "multi_stream_single_block": (lambda: multi_stream(blocks=1), BASE, {}),
    "multi_stream_1": (lambda: multi_stream(blocks=1, streams=1), {**BASE, "n": 1}, {}),
    "hyper_1": (lambda: conformance_graph(streams=1), {**BASE, "n": 1}, {"stream": 1}),
    "gated_mix": (_gated_mix, BASE, {}),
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
    "two_sources_shared": (lambda: _two_sources(True), BASE, {}),
    "two_sources": (lambda: _two_sources(False), BASE, {}),
    "capped": (_capped, BASE, {}),
    "written_read": (lambda: _written_read(eps=0.0), BASE, {}),
    "written_read_copy": (lambda: _written_read(1.0), BASE, {}),
    "near_copies_0.1": (lambda: _written_read(0.1), BASE, {}),
    "near_copies_0.01": (lambda: _written_read(0.01), BASE, {}),
    "scaled_copies": (_scaled_copies, BASE, {}),
    "parallel_block": (parallel_block, {"vocab": 64, "d_model": 32, "d_ff": 64, "heads": 4, "kv_heads": 1,
                                        "head_dim": 8}, {}),
}


def _model(case, optimizer):
    build, base, depth = CASES[case]
    graph = build()
    derivation = derive_for(graph, optimizer, init_independent_of=("depth",))
    return GraphModel(graph, derivation, parameterize(derivation, optimizer),
                      Shape(base, _ratios_of({"width": 1}), depth)), derivation


def _predict(case, name, batch=BATCH, seq=SEQ):
    model, _ = _model(case, OPTIMIZERS[name])
    return step_constants(model, OPTIMIZERS[name], batch=batch, seq_len=seq, betas=DEFAULT_BETAS)


@functools.lru_cache(maxsize=None)
def _measured(case, name, batch=BATCH, seq=SEQ, seeds=SEEDS):
    optimizer = OPTIMIZERS[name]
    model, derivation = _model(case, optimizer)
    _, base, depth = CASES[case]
    runs = [measure_first_step(model.graph, optimizer, base, {"width": 1}, batch=batch, seq=seq, seed=seed,
                               derivation=derivation, base_depth=depth)
            for seed in hashed_seeds(seeds, SEED_BLOCK)]
    return {key: np.array([run.gain[key] for run in runs]) for key in runs[0].gain}


def _misses(case, name, predicted, params=None, batch=BATCH, seq=SEQ, seeds=SEEDS, *, cancellations=()):
    """Predictions outside the measured gain's budget, with a separate bound for structural zeros."""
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
        pred = 0.0 if step is None else step.gain
        if pred == 0.0 or key in cancellations:
            if abs(pred) > resolution or abs(mean) > ZERO * total:
                misses.append((key, pred, mean))
        elif abs(pred) < resolution and abs(mean) < resolution:
            continue
        elif not mean or abs(pred / mean - 1.0) > BUDGET[name] + 2.0 * se / mean:
            misses.append((key, pred, mean))
    return misses


@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_a_sinkhorn_mixing_of_copies_matches_the_executed_step(name):
    """The Sinkhorn logits' cotangent is constant along the sources of copied streams: their gradient is zero in both
    (eps = 1e-6: up to its defect), the other gains within budget."""
    predicted = _predict("mixed_copies", name)
    assert _misses("mixed_copies", name, predicted, cancellations=(("W_res", 0), ("S_res", 0))) == []
    assert {"sinkhorn first-step quadrature", "stream second moments"} <= {s.name for s in predicted.stated}
    assert all(step.quadrature_error is None for step in predicted.params.values())     # no latent


def test_the_comparison_catches_a_sinkhorn_reading_independent_cotangents(monkeypatch):
    """Mutant: a Sinkhorn backward that reads its cotangent as independent entries (no annihilation of copies)."""
    backward = ExecutedLaw.backward
    monkeypatch.setattr(ExecutedLaw, "backward", lambda self, cotangent: backward(self, np.eye(len(cotangent))))
    assert _misses("mixed_copies", "adam", _predict("mixed_copies", "adam"))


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


@pytest.mark.parametrize(("case", "kind"), [("multi_stream_single_block", "mix"), ("multi_stream", "mix"),
                                            ("multi_stream_3", "mix"), ("hyper_single_block", "hyper_residual"),
                                            ("hyper", "hyper_residual")])
@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_mhc_stacks_match_with_a_directed_read_of_a_normalised_stream_mix(monkeypatch, case, kind, name):
    assert _misses(case, name, _predict(case, name)) == []
    _drop_mix_moments(monkeypatch, "lost", lambda op: op.kind == kind)
    with pytest.raises(UnsupportedFirstStepError, match=rf"op kind '{kind}'.*{LOST_DIRECTIONS}"):
        _predict(case, name)


@pytest.mark.parametrize("name", [
    "sgd",
    pytest.param("adam", marks=pytest.mark.xfail(
        strict=True, raises=pytest.fail.Exception,
        reason="the latent closure averages over uses without tracking which uses share a token row")),
])
def test_the_residual_gate_gain_with_colliding_token_rows(name):
    case = "multi_stream_vocab2"
    predicted = _predict(case, name)
    assert LATENT_QUADRATURE in predicted.stated
    assert 0 <= predicted.params["W_res1", 0].quadrature_error <= TOLERANCE
    misses = _misses(case, name, predicted, {"W_res1"})
    if misses:
        pytest.fail(f"residual gate gain outside budget: {misses}")


@pytest.mark.parametrize(("case", "missing", "refusal"), [
    ("gated_mix_reshaped", "along", r"output gradient's correlation along fixed axes is not derived"),
    ("gated_mix_normalised", "lost", LOST_DIRECTIONS),
])
@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_a_mix_of_streams_refuses_an_output_gradient_it_does_not_read(monkeypatch, case, missing, refusal, name):
    _drop_mix_moments(monkeypatch, missing, lambda op: op.kind == "mix")
    with pytest.raises(UnsupportedFirstStepError, match=rf"op kind 'mix'.*{refusal}"):
        _predict(case, name)


@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_a_gated_mix_of_streams_derives_its_mix_weights(name):
    """The mix weights, both embeddings (copy sums keep their common scale) and the Adam readout (its two-point loss
    signal) match the executed step."""
    predicted = _predict("gated_mix", name)
    params = ("W_res", "S_res", "E_gate", "embed")
    if name == "adam":
        params += ("head",)
        law = dataclasses.replace(predicted.params[("head", 0)].law, corr=0.0, coherence=None)
        assert law.loss_hits == (BASE["vocab"], None)
        assert LOSS_HIT_UNIFORM in predicted.stated
        n = BATCH * SEQ
        p = 1 / BASE["vocab"]
        hit, miss = (1 - p) ** 2, p ** 2
        chi = math.sqrt(2) * math.exp(math.lgamma((n + 1) / 2) - math.lgamma(n / 2))
        # Given h hits the variance is hit*chi²_h + miss*chi²_(n-h); the miss fraction is Beta((n-h)/2, h/2).
        root = chi * math.sqrt(hit) * sum(
            math.comb(n, h) * p ** h * (1 - p) ** (n - h)
            * hyp2f1(-0.5, (n - h) / 2, n / 2, 1 - miss / hit) for h in range(n + 1))
        expected = math.sqrt(2 / math.pi) * root / math.sqrt(n * p * (1 - p))
        ratio = law.grad_l1() / math.sqrt(law.numel * law.grad_f2())
        assert ratio == pytest.approx(expected, abs=1e-8)
    assert _misses("gated_mix", name, predicted, params) == []


def test_a_copy_sum_keeps_the_gate_gradients_shared_gaussian_scale():
    """The sum has the entry law of two independent Gaussians multiplied together."""
    delta = _predict("gated_mix", "adam").params[("E_gate", 0)].law.delta
    gaussian = math.sqrt(2 / math.pi)
    assert delta.abs / (delta.rms * gaussian) == pytest.approx((2 / math.pi) / gaussian, rel=1e-12)
    assert delta.kurt == pytest.approx(9.0, rel=1e-12)


def test_a_weighted_sum_multiplies_the_independent_scale_moments():
    """Four independent Gaussian weights add a chi_4 scale to the common Gaussian factor."""
    op = _gated_mix().tensors["mixed"].producer
    ctx = SimpleNamespace(size=lambda dim: BASE[dim.name], numel=lambda dims: math.prod(BASE[d.name] for d in dims))
    sc = StepContext(ctx, 1, 1, frozenset())
    normal = Stat(1.0, along=Along(0.0))
    scale = SharedScale(frozenset({0}), math.sqrt(2 / math.pi), 3.0)
    g = dataclasses.replace(normal, abs_mean=2 / math.pi, kurt=9.0, shared_scale=(scale,))
    weights = dataclasses.replace(normal, row=GAUSSIAN_ROWS)
    _, backward = mix_module.mixed_stream(sc, op, op.inputs, weights, normal, op.attrs["over"], op.attrs["targets"],
                                          32, 1.0)
    _, delta = backward(g)
    assert delta.abs / delta.rms == pytest.approx((2 / math.pi) * 3 * math.sqrt(2 * math.pi) / 8, rel=1e-12)
    assert delta.kurt == pytest.approx(9 * 1.5, rel=1e-12)


@pytest.mark.parametrize("attenuation", [0.5, 1.0])
def test_growing_mix_adjoints_share_the_output_radial_probe(attenuation):
    graph = Graph()
    n, d = graph.dim("n", width=1), graph.dim("d", width=1)
    w = graph.input("weights", n, encoding="dense")
    x = graph.linear(graph.input("input", d, encoding="dense"), (n, d), "values")
    y = graph.mix(w, x, n, "mix")
    count, width = 4, 8
    sc = _local({n: count, d: width}, graph=graph)
    one = np.ones((1, 1))
    moments = Projection(Lost(), one, one, one).normalised(attenuation, width, ("norm", 0))
    incoming = Stat(math.sqrt(1 - moments.removed_ms), along=Along(0.0), lost=moments)
    normal = Stat(1.0, along=Along(0.0))
    dw, dx = _back(y, [normal, normal], incoming, sc)
    radial = (1 - attenuation) ** 2
    assert dw.rms ** 2 == pytest.approx(width * ((1 - 1 / count) * incoming.rms ** 2 + radial / count))

    def share(g):
        return Projection(g.lost, g.base_ms * one, one, one).shares().item()

    assert share(dw) == pytest.approx(width * radial, abs=0.0)
    assert share(dx) == pytest.approx(radial, abs=0.0)
    joined = _total([dw, dx], normal, width)
    assert share(joined) == pytest.approx((math.sqrt(width) + 1) ** 2 * radial, rel=1e-12, abs=0.0)


def test_a_negative_mix_scale_preserves_the_sign_of_stored_lost_directions():
    op = next(op for op in conformance_graph().ops if op.kind == "hyper_residual")
    ctx = SimpleNamespace(size=lambda dim: 1, numel=lambda dims: 1)
    sc = StepContext(ctx, 1, 1, frozenset())
    one = np.ones((1, 1))
    values = Stat(1.0, along=Along(0.0))
    weights = Stat(1.0, along=Along(1.0), value=np.ones(1))
    attenuation, width, scale = 0.5, 16, -2.0
    moments = Projection(Lost(), one, one, one).normalised(attenuation, width, ("norm", 0))
    g = Stat(math.sqrt(1 - moments.removed_ms), along=Along(0.0), lost=moments)
    _, backward = mix_module.mixed_stream(sc, op, op.inputs[2:], weights, values, (), op.inputs[2].dims, width, scale)
    dw, _ = backward(g)
    assert dw.lost.stored
    assert dw.lost.psi.item() == pytest.approx(scale * math.sqrt(width))
    assert dw.lost.chi.item() == pytest.approx(scale * math.sqrt(width) * attenuation)
    assert dw.lost.s.item() == pytest.approx(attenuation ** 2)
    assert dw.rms == pytest.approx(abs(scale) * math.sqrt(width) * (1 - attenuation))


@pytest.mark.parametrize("case", ["gated_mix_reshaped", "gated_mix_normalised"])
@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_a_gated_mix_derives_its_mix_weights_through_a_reshape_or_norm(case, name):
    assert _misses(case, name, _predict(case, name), ("W_res", "S_res")) == []


def _over_one(monkeypatch, mutant=False):
    """Record the incoming one-stream moment, or drop its value adjoint's moments."""
    rule, seen = mix_module.mixed_stream, []

    def recorded(sc, op, operands, w, x, over, targets, rest, scale):
        out, backward = rule(sc, op, operands, w, x, over, targets, rest, scale)

        def back(g):
            dw, dx = backward(g)
            if sc.ctx.numel(over) == sc.ctx.numel(targets) == 1 and g.lost is not None:
                one = np.ones((1, 1))
                seen.append(directed(g.lost, one, one).item())
                if mutant and not g.lost.empty:
                    dx = dataclasses.replace(dx, lost=None)
            return dw, dx
        return out, back

    monkeypatch.setattr(mix_module, "mixed_stream", recorded)
    return seen


@pytest.mark.parametrize("case", ["multi_stream_1", "hyper_1"])
@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_one_stream_hands_its_values_the_output_gradient_s_share(monkeypatch, case, name):
    seen = _over_one(monkeypatch)
    predicted = _predict(case, name)
    assert any(0.0 < q < 1.0 for q in seen)
    assert _misses(case, name, predicted) == []
    monkeypatch.undo()
    _over_one(monkeypatch, mutant=True)
    with pytest.raises(UnsupportedFirstStepError, match=rf"op kind '(expand|mix|hyper_residual)'.*{LOST_DIRECTIONS}"):
        _predict(case, name)


def _executed_share(a, cov, weights, draws=4096, rest=256):
    """The input's directed share and standard error under a projected cotangent."""
    gen = torch.Generator().manual_seed(0)
    if np.isscalar(weights):
        mean = weights
        w = mean + math.sqrt(1 - mean ** 2) * torch.randn(draws, 1, 1, len(cov), generator=gen, dtype=torch.float64)
    else:
        w = torch.from_numpy(weights.reshape(1, 1, 1, -1))
    x = torch.randn(draws, 1, 1, rest, generator=gen, dtype=torch.float64, requires_grad=True)
    y = mix_module.mix_values(w, x, 1, n_targets=1)
    root = torch.from_numpy(np.linalg.cholesky(cov))
    h = torch.einsum("ts,bpsr->bptr", root, torch.randn(y.shape, generator=gen, dtype=torch.float64))
    unit = (y / y.norm(dim=(-2, -1), keepdim=True)).detach()
    (dx,) = torch.autograd.grad(y, x, h - a * (h * unit).sum(dim=(-2, -1), keepdim=True) * unit)
    along = ((dx * x / x.norm(dim=-1, keepdim=True)).sum(-1) ** 2).flatten().detach().numpy()
    energy = dx.square().sum(-1).flatten().numpy()
    share = rest * along.mean() / energy.mean()
    return share, rest * (along - share / rest * energy).std(ddof=1) / (math.sqrt(draws) * energy.mean())


@pytest.mark.parametrize("a", [0.0, 0.5, 0.9])
@pytest.mark.parametrize("targets", [1, 4])
def test_a_one_source_mix_hands_its_values_the_executed_share(a, targets):
    """Compare the directed variance in actual gradient units with autograd."""
    op = next(op for op in conformance_graph().ops if op.kind == "hyper_residual")
    base = {**BASE, "n": targets}
    ctx = SimpleNamespace(size=lambda dim: base[dim.name], numel=lambda dims: math.prod(base[d.name] for d in dims))
    sc = StepContext(ctx, batch=1, seq_len=1, tracked=frozenset())
    root = (np.tril(np.full((4, 4), 0.5)) + np.diag([0.5, 0.3, 0.2, 0.1]))[:targets, :targets]
    cov = root @ root.T / np.outer(np.linalg.norm(root, axis=1), np.linalg.norm(root, axis=1))
    rest = 256
    weights = np.array([0.2, 0.5, 0.6, 0.9])[:targets]
    w = latent_module.valued(weights, Stat(1.0), sc, ())
    values = Stat(1.0, along=Along(0.0))
    _, backward = mix_module.mixed_stream(sc, op, op.inputs[2:], w, values, (), op.inputs[2].dims, rest, 1.0)
    removed = Projection(Lost(), cov, w.along.second(targets), np.ones((targets, 1))).normalised(a, rest, ("norm", 0))
    g = Stat(math.sqrt(1 - removed.removed_ms), along=Along(0.0, cov), lost=removed)
    dw, dx = backward(g)
    one = np.ones((1, 1))
    predicted = directed(dx.lost, dx.base_ms * one, one).item() / dx.rms ** 2
    assert predicted == pytest.approx((1 - a) ** 2 / (1 - a * (2 - a) / rest), rel=1e-13)
    if targets == 1:
        assert dw.rms ** 2 == pytest.approx(rest * (1 - a) ** 2, rel=1e-13)
    # The single source's share is independent of the realised weights.
    for weight_law in (weights, 0.5) if targets > 1 else (weights,):
        share, se = _executed_share(a, cov, weight_law, rest=rest)
        assert share == pytest.approx(predicted, abs=4 * se)
        if a:
            assert share != pytest.approx(1 - a, abs=4 * se)
    if targets > 1 and a:
        _, unconditioned = mix_module.mixed_stream(sc, op, op.inputs[2:], Stat(1.0, along=Along(0.5)), values,
                                                   (), op.inputs[2].dims, rest, 1.0)
        with pytest.raises(UnsupportedFirstStepError, match="per-use weights are unconditioned"):
            unconditioned(g)


def test_directed_moments_match_two_explicit_projections():
    """A second norm with unequal gains preserves the covariance between every pair of probes."""
    rng = np.random.default_rng(23)
    draws, r = 40_000, 5
    x = np.array([0.5, 1.0, 2.0])[:, None] * rng.normal(size=(3, r))
    eps = 0.25
    ms = np.mean(x ** 2, axis=1)
    gain = 1 / np.sqrt(ms + eps)
    y = x * gain[:, None]
    x_probes, y_probes = (a / np.sqrt(np.mean(a ** 2) * r) for a in (x, y))
    weights = np.array([[0.6], [-0.2], [0.7]])
    variance = float(np.mean(weights ** 2))
    sigma = weights @ weights.T / variance
    mix = weights.T @ y_probes
    read_fraction = 0.75
    one = np.ones((1, 1))
    read = Projection(Lost(), one, one, one).normalised(read_fraction, r, ("read", 0))
    streams = mapped(read, weights, weights / np.linalg.norm(mix))

    graph = Graph()
    n, d = graph.dim("rows", base_size=3), graph.dim("features", width=1)
    op = graph.norm(graph.input("x", (n, d)), "ny", gain=False, over=(d,), eps=eps).producer
    size = {n: 3, d: r}.__getitem__
    sc = StepContext(SimpleNamespace(size=size, numel=lambda dims: math.prod(map(size, dims))), 1, 1, frozenset())
    gram = x_probes @ x_probes.T
    x_stat = Stat(math.sqrt(ms.mean()), along=Along(0.0, gram), row=frozenset({d}))
    incoming = Stat(math.sqrt(variance - streams.removed_ms), along=Along(0.0, sigma), lost=streams)
    (result,) = PRIMITIVES["norm"].first_step(op, [x_stat], None, sc).backward(incoming)
    expected = directed(result.lost, result.base_ms * result.along.second(3), gram)

    unit = mix / np.linalg.norm(mix)
    read_projector = np.eye(r) - read_fraction * unit.T @ unit
    projector = np.eye(r) - np.einsum("fi,fj->fij", y, y) / r
    jacobian = (weights[:, 0] * gain)[:, None, None] * (read_projector @ projector)
    probe_map = jacobian @ x_probes.T
    np.testing.assert_allclose(expected, np.einsum("fiq,sip->fqsp", probe_map, probe_map), rtol=1e-12, atol=0.0)
    assert result.rms ** 2 == pytest.approx(np.square(jacobian).sum() / (3 * r), rel=1e-12, abs=0.0)

    h = rng.normal(size=(draws, r))
    g_rows = np.einsum("di,fij->dfj", h, jacobian)
    probes = g_rows @ x_probes.T
    samples = np.einsum("dfq,dsp->dfqsp", probes, probes)
    se = samples.std(axis=0, ddof=1) / math.sqrt(draws)
    np.testing.assert_allclose((samples.mean(axis=0) - expected) / se, 0.0, atol=5.0, rtol=0.0)
    energy = np.mean(g_rows ** 2, axis=(1, 2))
    assert result.rms ** 2 == pytest.approx(energy.mean(), abs=5 * energy.std(ddof=1) / math.sqrt(draws))


def test_a_keyed_merge_matches_a_shared_projection_in_numpy():
    """The two maps read independent base rows and transport the same coefficient."""
    rng = np.random.default_rng(31)
    draws, attenuation = 40_000, 0.65
    rows = np.array([[1.0, 0.0, 0.5], [0.5, 1.0, -0.2]])
    gram, sigma = rows @ rows.T, np.diag([1.7, 0.4])
    maps = (np.array([[1.3, 0.0], [0.2, 0.0]]), np.array([[0.0, -0.4], [0.0, 1.1]]))
    moments = Projection(Lost(), sigma, gram, np.ones((2, 1))).normalised(attenuation, rows.shape[1], ("norm", 0))
    parts = []
    for left in maps:
        carried = mapped(moments, left, None)
        ms, along = of_second(left @ sigma @ left.T, 0.0)
        parts.append(Stat(math.sqrt(ms - carried.removed_ms), along=along, lost=carried))
    value = Stat(1.0, along=Along(0.0, gram))
    merged = _total(parts, value, rows.size)
    unknown = _total(parts, Stat(1.0, along=None), rows.size)
    assert unknown.lost is None and "probe Gram" in unknown.lost_reason
    rounded = dataclasses.replace(parts[1], lost=dataclasses.replace(parts[1].lost, s=np.nextafter(moments.s, np.inf)))
    np.testing.assert_array_equal(_total([parts[0], rounded], value, rows.size).lost.s, moments.s)
    disagrees = dataclasses.replace(rounded, lost=dataclasses.replace(rounded.lost, s=2 * moments.s))
    with pytest.raises(FirstStepRefused, match="disagree on the second moments"):
        _total([parts[0], disagrees], value, rows.size)
    expected = directed(merged.lost, merged.base_ms * merged.along.second(2), gram)

    bases = rng.standard_normal((draws, *rows.shape)) * np.sqrt(sigma.diagonal())[:, None]
    unit = rows / np.linalg.norm(rows)
    coefficient = attenuation * np.einsum("dfq,fq->d", bases, unit)
    gradients = (maps[0] + maps[1]) @ (bases - coefficient[:, None, None] * unit)
    probes = gradients @ rows.T
    samples = np.einsum("dfq,dsp->dfqsp", probes, probes)
    # Five standard errors per second moment, estimated from independent draws.
    se = samples.std(axis=0, ddof=1) / math.sqrt(draws)
    np.testing.assert_allclose((samples.mean(axis=0) - expected) / se, 0.0, atol=5.0, rtol=0.0)
    energy = np.mean(gradients ** 2, axis=(1, 2))
    assert merged.rms ** 2 == pytest.approx(energy.mean(), abs=5 * energy.std(ddof=1) / math.sqrt(draws))


def test_a_fixed_jacobian_carries_the_coefficients_of_a_projected_cotangent():
    unit = np.array([0.6, 0.8])
    one = np.ones((1, 1))
    attenuation = 0.75
    moments = Projection(Lost(), one, one, one).normalised(attenuation, len(unit), ("norm", 0))
    g = Stat(math.sqrt(1 - moments.removed_ms), along=Along(0.0), lost=moments)
    jacobian = np.array([[1.0, 0.5], [-0.5, 2.0]])
    op = SimpleNamespace(kind="test")
    g = latent_module.fixed_lost(op, g, unit, _local({}))
    cotangent = latent_module._cotangent(op, g, len(unit))
    projected = latent_module._project_cotangent(op, cotangent, jacobian, None)
    out = latent_module._through(g, cotangent, jacobian, *projected)
    radial = np.eye(len(unit)) - attenuation * np.outer(unit, unit)
    np.testing.assert_allclose(out.rms ** 2 * out.stored_second(2), jacobian.T @ radial @ radial @ jacobian)
    assert out.lost.keys == moments.keys
    np.testing.assert_array_equal(out.lost.s, moments.s)
    np.testing.assert_allclose(out.lost.psi[0, :, 0], jacobian.T @ unit)
    np.testing.assert_allclose(out.lost.chi[0, :, 0], attenuation * jacobian.T @ unit)


def test_a_sum_without_freshness_refuses_uncorrelated_summands_that_share_sources():
    graph = Graph()
    d = graph.dim("features", width=1)
    u, v = (graph.input(name, d, encoding="dense") for name in ("u", "v"))
    p = graph.scale(graph.add(u, v, "sum"), ONE, name="p", base_factor=math.sqrt(0.5))
    q = graph.scale(graph.add(u, graph.scale(v, ONE, name="minus_v", base_factor=-1.0), "difference"),
                    ONE, name="q", base_factor=math.sqrt(0.5))
    shared = graph.add(p, q, "shared").producer
    draw = graph.bias(graph.linear(u, d, "weight"), "zero_bias")
    fresh = graph.add(u, draw, "fresh").producer
    prov = provenance.init_provenance(graph)
    assert not provenance.fresh_sum(((p,), (q,)), prov, InitLaw.GAUSSIAN)
    assert not provenance.fresh_sum(((u,), (fresh.output,)), prov, InitLaw.GAUSSIAN)
    sc = StepContext(SimpleNamespace(numel=lambda dims: 8 if dims else 1, init_law=InitLaw.GAUSSIAN),
                     1, 1, frozenset(), provenance=prov)
    one = np.ones((1, 1))
    moments = Projection(Lost(), one, one, one).normalised(1.0, 8, ("norm", 0))
    base = Stat(1.0, along=Along(0.0))
    g = dataclasses.replace(base, rms=math.sqrt(1 - moments.removed_ms), lost=moments)

    def split(op):
        return PRIMITIVES["add"].first_step(op, [base, base], None, sc).backward(g)

    # The shared sum is sqrt(2) u. Projecting twice onto summands would report 3/4 instead of zero along u.
    with pytest.raises(UnsupportedFirstStepError, match="shared summands.*freshness"):
        split(shared)
    for branch in split(fresh):
        assert directed(branch.lost, one, one).item() == pytest.approx(0.5)


def test_an_affine_offset_does_not_supply_summand_freshness():
    g = Graph()
    d = g.dim("d", width=1)
    scalar = g.dim("scalar", base_size=1)
    x = g.input("x", d, encoding="dense")
    draw = g.linear(x, d, "draw")
    a = g.offset(draw, "shifted", value=1.0)
    shifted_sum = g.add(draw, g.offset(g.zero(x), "one", value=1.0), "shifted_sum")
    zero_shift = g.offset(draw, "zero_shift", value=0.0)
    seed = g.zero(g.input("seed", scalar, encoding="dense"))
    b = g.expand(g.bias(seed, "bias", zero_init=False), (d,), "broadcast", new=())
    y = g.add(a, b, "sum")
    prov = provenance.init_provenance(g)
    assert provenance.fresh_sum(((draw,), (b,)), prov, InitLaw.GAUSSIAN)
    assert provenance.fresh_sum(((zero_shift,), (b,)), prov, InitLaw.GAUSSIAN)
    assert not provenance.fresh_sum(((a,), (b,)), prov, InitLaw.GAUSSIAN)
    assert not provenance.fresh_sum(((shifted_sum,), (b,)), prov, InitLaw.GAUSSIAN)
    delta = 0.01
    parts = [(Along(1 / math.sqrt(2)), math.sqrt(2)), (Along(0.0), delta)]
    assert summand_projections(parts)[1] == pytest.approx(delta ** 2 / (2 + delta ** 2))
    row = np.tile([-1.0, 1.0], 32) + 1.0 + delta  # condition on S = 1
    exact = row.mean() ** 2 / np.square(row).mean()
    assert exact == pytest.approx((1 + delta) ** 2 / (1 + (1 + delta) ** 2))
    assert exact > 0.5

    sc = _local({d: len(row)})
    sc.provenance = prov
    one = np.ones((1, 1))
    radial = Projection(Lost(), one, one, one).normalised(1.0, len(row), ("norm", 0))
    g_out = Stat(math.sqrt(1 - radial.removed_ms), along=Along(0.0), lost=radial)
    da, db = _back(y, [Stat(rms, along=along) for along, rms in parts], g_out, sc)
    assert da.lost.empty and db.lost.empty
    assert da.rms == db.rms == g_out.rms
    assert LOST_DIRECTIONS_DROPPED in sc.stated
    assert any(("add", "sum") in sites for reason, sites in sc.lost_drops.items()
               if reason.startswith("summand freshness"))


def test_flattened_rms_norm_carries_the_directed_moments_of_copies_plus_a_write():
    rng = np.random.default_rng(43)
    rows, width, eps = 3, 8, 0.25
    row, branch = rng.standard_normal((2, width))
    write = np.array([0.25, 0.75, 1.25])[:, None] * branch
    values = row + write
    ms = np.mean(values ** 2)
    probes = values / math.sqrt(width * ms)
    gram = probes @ probes.T

    g = Graph()
    n, d, flat = g.dim("n", base_size=rows), g.dim("d", width=1), g.dim("flat", width=1)
    copies = g.expand(g.input("row", d, encoding="dense"), (n, d), "copies", new=(0,))
    x = g.add(copies, g.input("write", (n, d), encoding="dense"), "X")
    y = g.reshape(x, (flat,), "flatten")
    z = g.norm(y, "norm", gain=False, eps=eps)
    split = g.reshape(y, (n, d), "split")
    sc = _local({n: rows, d: width, flat: rows * width})
    x_stat = Stat(math.sqrt(ms), along=Along(0.0, gram))
    fold = PRIMITIVES["reshape"].first_step(y.producer, [x_stat], None, sc)
    assert fold.along is None     # The copies correlate entries along the newly growing axis.
    y_stat = Stat(x_stat.rms, along=fold.along, row=fold.row)
    (dy,) = _back(z, [y_stat], Stat(1.0, along=Along(0.0)), sc)
    (dx,) = fold.backward(dy)
    assert dx.lost.keys == dy.lost.keys == (("norm", 0, 0),)
    np.testing.assert_array_equal(dx.lost.s, dy.lost.s)
    expected = directed(dx.lost, dx.base_ms * dx.along.second(rows), gram)

    draws = 20_000
    base = rng.standard_normal((draws, rows, width))
    radial = np.einsum("dfi,fi->d", base, values) / (values.size * (ms + eps))
    grad = (base - radial[:, None, None] * values) / math.sqrt(ms + eps)
    read = grad @ probes.T
    products = np.einsum("dfq,dsp->dfqsp", read, read)
    # Each directed second moment must agree within five Monte Carlo standard errors.
    se = products.std(axis=0, ddof=1) / math.sqrt(draws)
    np.testing.assert_allclose((products.mean(axis=0) - expected) / se, 0.0, atol=5.0, rtol=0.0)
    actual_cov = np.einsum("dfi,dsi->dfs", grad, grad) / width
    cov_se = actual_cov.std(axis=0, ddof=1) / math.sqrt(draws)
    cov = dx.lost.covariance(dx.base_ms * dx.along.second(rows))
    np.testing.assert_allclose((actual_cov.mean(axis=0) - cov) / cov_se, 0.0, atol=5.0, rtol=0.0)

    (roundtrip,) = _back(split, [y_stat], dx, sc)
    assert roundtrip.lost.keys == dy.lost.keys
    for field in ("psi", "chi", "s", "deficit"):
        np.testing.assert_allclose(getattr(roundtrip.lost, field), getattr(dy.lost, field), rtol=1e-14, atol=0.0)
    per_row = Projection(Lost(), np.eye(rows), gram, np.eye(rows)).normalised(0.5, width, ("per_row", 0))
    incoming = dataclasses.replace(dx, lost=per_row)
    (unmapped,) = _back(split, [y_stat], incoming, sc)
    assert unmapped.lost is None and "does not map the fixed rows" in unmapped.lost_reason


@pytest.mark.parametrize("suffix", [False, True])
def test_folding_whole_rows_maps_along_in_both_directions(suffix):
    g = Graph()
    m, n, d, wide = g.dim("m"), g.dim("n"), g.dim("d", width=1), g.dim("wide", width=1)
    x = g.input("x", (n, d, m) if suffix else (m, n, d), encoding="dense")
    y = g.reshape(x, (wide, m) if suffix else (m, wide), "fold")
    sc = _local({m: 2, n: 3, d: 4, wide: 12})
    coarse = np.array([[1.0, -0.4], [-0.4, 1.0]])
    fine = np.eye(6)
    first, second = ([0, 2, 4], [1, 3, 5]) if suffix else ([0, 1, 2], [3, 4, 5])
    fine[first, second] = fine[second, first] = coarse[0, 1]
    fold = PRIMITIVES["reshape"].first_step(y.producer, [Stat(1.0, along=Along(0.0, fine))], None, sc)
    np.testing.assert_array_equal(fold.along.cov, coarse)
    (dx,) = fold.backward(Stat(1.0, along=Along(0.0, coarse)))
    np.testing.assert_array_equal(dx.along.cov, fine)


def test_an_interleaving_regroup_states_that_its_unmapped_probe_is_dropped():
    g = Graph()
    ids, vocab = g.dim("ids"), g.dim("vocab")
    heads, channels = g.dim("heads", width=1), g.dim("channels")
    width = g.dim("width", width=1)
    x = g.linear(g.input("ids", ids), (heads, channels), "map")
    y = g.reshape(x, (width,), "regroup")
    g.loss(g.linear(g.norm(y, "norm", gain=False, eps=0.25), vocab, "head"))
    model = _fixed_model(g, {"ids": 8, "vocab": 8, "heads": 8, "channels": 2, "width": 16})
    result = step_constants(model, SGD, betas=DEFAULT_BETAS)
    assert LOST_DIRECTIONS_DROPPED in result.stated
    assert ("reshape", "regroup") in result.lost_drops["the reshape does not map the fixed rows of lost directions"]
    assert result.backward[x.name][0] == result.backward[y.name][0] > 0.0


def test_silu_adjoint_uses_the_gaussian_own_row_variance():
    graph = Graph()
    n, d = graph.dim("n"), graph.dim("d", width=1)
    weights = graph.input("weights", n, encoding="dense")
    values = graph.input("values", (n, d), encoding="dense")
    read = graph.mix(weights, values, n, "read")
    x = graph.linear(read, d, "x")
    y = graph.act(x, "silu", name="silu")
    norm = graph.norm(y, "norm", gain=False, eps=0.0)
    width = 64
    sc = _local({n: 2, d: width}, graph=graph)
    r = 0.05

    def mean(f):
        return quad(lambda z: f(z) * math.exp(-z * z / 2) / math.sqrt(2 * math.pi), -12, 12)[0]

    def derivative(z):
        p = expit(r * z)
        return p + r * z * p * (1 - p)

    y_ms = mean(lambda z: (r * z * expit(r * z)) ** 2)
    overlap = mean(lambda z: z * r * z * expit(r * z) * derivative(z)) / math.sqrt(y_ms)
    own_ms = mean(lambda z: (z * derivative(z)) ** 2)
    expected = own_ms - overlap ** 2
    derivative_ms = mean(lambda z: derivative(z) ** 2)
    assert derivative_ms - overlap ** 2 < 0 < expected
    (dy,) = _back(norm, [Stat(math.sqrt(y_ms))], Stat(1.0, along=Along(0.0)), sc)
    (dx,) = _back(y, [Stat(r, row=GAUSSIAN_ROWS, along=Along(0.0))], dy, sc)
    one = np.ones((1, 1))
    key = dx.lost.keys.index((y.name, sc.layer, 0))
    assert dx.lost.chi[key].item() == 0.0
    assert y_ms * dx.lost.s[key, key] == pytest.approx(own_ms - derivative_ms)
    assert (y_ms * directed(dx.lost, dx.base_ms * one, one)).item() == pytest.approx(expected)

    (dread,) = _back(x, [Stat(r, along=Along(0.0))], dx, sc)
    p = np.array([0.75, 0.25])
    value_rms = r / np.linalg.norm(p)
    dw, dv = _back(read, [valued(p, Stat(1.0), sc, (n,)), Stat(value_rms, along=Along(0.0))], dread, sc)
    gram = np.eye(2)
    cov = derivative_ms * gram + (expected - derivative_ms) * np.outer(p, p) / (p @ p)
    np.testing.assert_allclose(y_ms * dw.rms ** 2 * dw.stored_second(2) / (width * value_rms ** 2), cov, rtol=1e-8)
    np.testing.assert_allclose(y_ms * directed(dv.lost, dv.base_ms * dv.along.second(2), gram),
                               np.einsum("fs,qt->fqst", np.outer(p, p), cov), rtol=1e-8)


def test_conditioned_mix_uses_the_base_shape_softmax_weights_for_the_probe():
    g = Graph()
    n, d = g.dim("n"), g.dim("d", width=1)
    logits = g.input("logits", n, encoding="dense")
    weights = g.feature_softmax(logits, n, "weights")
    y = g.mix(weights, g.input("values", (n, d), encoding="dense"), n, "mix")
    width = 64
    sc = _local({n: 2, d: width})
    normal = Stat(1.0, along=Along(0.0))
    p = np.array([0.75, 0.25])
    one = np.ones((1, 1))
    radial = Projection(Lost(), one, one, one).normalised(1.0, width, ("norm", 0))
    incoming = dataclasses.replace(normal, rms=math.sqrt(1 - radial.removed_ms), lost=radial)
    dp, _ = _back(y, [valued(p, normal, sc, (n,)), normal], incoming, sc)
    (dl,) = _latent_rule(weights, [np.log(p)], sc).backward(dp)
    probe = 3 * np.array([1.0, -1.0]) / (8 * math.sqrt(10))
    np.testing.assert_allclose(dl.lost.deficit / width, np.outer(probe, probe))


def test_a_conditioned_activation_maps_stored_lost_directions_entrywise():
    g = Graph()
    n = g.dim("n")
    gates = g.act(g.input("logits", n, encoding="dense"), "sigmoid", "gates")
    p = np.array([0.75, 0.5])
    unit = np.array([0.6, -0.8])
    excess = 0.5 * np.outer(unit, unit)
    moments = Lost((("excess", 0, 0),), unit[None, :, None], np.zeros((1, 2, 1)), np.array([[0.5]]),
                   -excess, stored=True)
    incoming = Stat(math.sqrt(1 - moments.removed_ms), along=Along(0.0), lost=moments)
    (dlogits,) = _latent_rule(gates, [np.log(p / (1 - p))], _local({n: 2})).backward(incoming)
    derivative = p * (1 - p)
    assert dlogits.lost.stored
    np.testing.assert_allclose(dlogits.rms ** 2 * dlogits.stored_second(2),
                               np.outer(derivative, derivative) * (np.eye(2) + excess))


def test_relu_preserves_the_own_row_read_and_refuses_reexpression():
    graph = Graph()
    d = graph.dim("features", width=1)
    x = graph.input("x", d, encoding="dense")
    norm = graph.norm(x, "norm", gain=False, eps=1.0)
    relu = graph.act(norm, "relu", name="relu")
    fixed = graph.input("fixed", (), encoding="dense")
    copies = graph.expand(fixed, (d,), "copies", new=(0,))
    sc = StepContext(SimpleNamespace(size=lambda d: 8, numel=lambda dims: 8 if dims else 1), 1, 1, frozenset())
    one = np.ones((1, 1))
    moments = Projection(Lost(), one, one, one).normalised(0.6, 8, ("downstream_norm", 0))
    stat = Stat(1.0, along=Along(0.0))
    (through_relu,) = PRIMITIVES["act"].first_step(relu.producer, [stat], None, sc).backward(
        dataclasses.replace(stat, rms=math.sqrt(1 - moments.removed_ms), lost=moments))
    assert through_relu.lost.own_only
    assert directed(through_relu.lost, through_relu.base_ms * one, one).item() == pytest.approx(0.4 ** 2 / 2)
    (through_norm,) = PRIMITIVES["norm"].first_step(norm.producer, [stat], None, sc).backward(through_relu)
    assert directed(through_norm.lost, through_norm.base_ms * one, one).item() == pytest.approx((0.5 * 0.4) ** 2 / 4)
    fixed_stat = Stat(1.0, along=Along(1.0))
    with pytest.raises(UnsupportedFirstStepError, match=LOST_DIRECTIONS):
        PRIMITIVES["expand"].first_step(copies.producer, [fixed_stat], None, sc).backward(through_relu)


def test_the_copy_sum_reads_a_per_use_projector_with_a_zero_row():
    graph = Graph()
    n, d = graph.dim("rows", base_size=3), graph.dim("features", width=1)
    copies = graph.expand(graph.input("c", n), (n, d), "copies", new=(1,))
    width = 5
    sc = _local({n: 3, d: width})
    c = np.array([0.0, 2.0, 1.0])
    ms = float(np.mean(c ** 2))
    eps = ms / 3
    norm = graph.norm(copies, "norm", gain=False, eps=eps)
    sigma = np.full((3, 3), 0.25) + 0.75 * np.eye(3)
    stat = Stat(1.0, along=Along(0.0))
    entries = valued(c, stat, sc, (n,))
    rows = dataclasses.replace(entries, row=frozenset(copies.dims))
    (g,) = _back(norm, [rows], Stat(1.0, along=Along(0.0, sigma)), sc)
    (read,) = _back(copies, [entries], g, sc)
    projector = np.eye(3) - 0.75 * np.outer(c, c) / (c @ c)
    np.testing.assert_allclose(read.rms ** 2 * read.stored_second(3), width / (ms + eps) * projector @ sigma @ projector)
    with pytest.raises(UnsupportedFirstStepError, match="per-use copied values are unconditioned"):
        _back(copies, [stat], g, sc)


def test_an_unbounded_mixing_of_streams_is_refused():
    graph = _mixed_copies(sinkhorn=False)
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    model = GraphModel(graph, derivation, parameterize(derivation, ADAM), Shape(BASE, _ratios_of({"width": 1}), {}))
    with pytest.raises(UnsupportedFirstStepError, match="mix.*sums over the sources are not bounded"):
        step_constants(model, ADAM, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS)


def test_a_step_that_is_not_entrywise_refuses_copied_inputs():
    model, _ = _model("mixed_copies", MUON)
    with pytest.raises(UnsupportedFirstStepError, match="correlated along fixed axes.*not entrywise"):
        step_constants(model, MUON, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS)


def test_hyper_residual_rms_keeps_the_cross_term_of_nonzero_means():
    """Constant streams and writes add coherently: RMS(2 + 3 * 5) = 17, including the means' cross term."""
    op = next(op for op in conformance_graph().ops if op.kind == "hyper_residual")
    ctx = SimpleNamespace(size=lambda dim: BASE[dim.name],
                          numel=lambda dims: math.prod(BASE[dim.name] for dim in dims), factor=lambda op: 1.0)
    xs = [Stat(rms, rho=1.0, along=Along(1.0)) for rms in (2.0, 1 / BASE["n"], 3.0, 5.0)]
    primitive = PRIMITIVES["hyper_residual"]
    rule = primitive.first_step(op, xs, None, StepContext(ctx, batch=1, seq_len=1, tracked=frozenset()))
    values = [torch.full((1, 1, *(BASE[d.name] for d in tensor.dims)), stat.rms, dtype=torch.float64)
              for tensor, stat in zip(op.inputs, xs)]
    actual = primitive.run(op, values, None, ctx)
    assert rule.rms == pytest.approx(float(actual.square().mean().sqrt()), rel=1e-12)
    assert rule.rms == pytest.approx(17.0, rel=1e-12)
    assert rule.along.mean * rule.rms == pytest.approx(float(actual.mean()), rel=1e-12)


def test_executed_law_reads_the_executed_sinkhorn():
    """Its Jacobian is autograd's of `torch_ops.sinkhorn` per draw; the shift-averaged moments have one mean square per
    entry; a cotangent constant along the rows has (at eps = 0) the projection the rule applies."""
    law = ExecutedLaw(4, 20, 1e-6, 0.9)
    z = law._z[:3].clone()
    jacobian = torch.autograd.functional.jacobian(lambda v: sinkhorn(v, 20, 1e-6).reshape(3, -1), z)
    per_draw = torch.stack([jacobian.reshape(3, 16, 3, 16)[i, :, i] for i in range(3)]).numpy()
    np.testing.assert_allclose(law._jacobian[:3], per_draw, rtol=0, atol=1e-14)
    np.testing.assert_allclose(np.diag(law.second), law.ms, rtol=1e-12)
    covariance, _, _ = law.backward(np.eye(16))
    np.testing.assert_allclose(np.diag(covariance), np.mean(np.diag(covariance)), rtol=1e-12)
    assert law.output_correlation(1.0) == pytest.approx(1.0, rel=1e-12)
    exact = ExecutedLaw(4, 20, 0.0, 0.9)
    rows = np.kron(np.ones((4, 4)), np.eye(4))     # constant along the rows (sources), any along the columns
    assert np.abs(exact.backward(rows)[0]).max() < 1e-12 * np.abs(exact.backward(np.eye(16))[0]).max()
    assert SAMPLES == law._out.shape[0]


def _copies(g, width=1):
    vocab, d, n = g.dim("vocab"), g.dim("d", width=width), g.dim("n")
    x = g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies", new=(0,))
    return vocab, d, n, x


def _gated_read(offset=0.5):
    """Copies read by a gate (sigmoid(.) + offset) times a learned gain: the read's mean square is the gate's second
    moment along the streams, n ms + n (n - 1) mean^2, so it reads the mean the offset and the gain carry."""
    g = Graph()
    vocab, d, n, x = _copies(g)
    z = g.bias(g.linear(g.norm(x, "xh", gain=False), (n,), "W_pre"), "S_pre")
    gate = g.gain(g.offset(g.act(z, "sigmoid", name="sig"), "shift", value=offset), "alpha", (n,))
    g.loss(g.linear(g.mix(gate, x, n, "read"), vocab, "head"))
    g.freeze("alpha")  # this fixture measures the forward gain reading
    return g


def _gated_model(graph):
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    return GraphModel(graph, derivation, parameterize(derivation, ADAM), Shape(BASE, _ratios_of({"width": 4}), {}))


def _read_rms(graph, seeds=8):
    rms = []
    for seed in hashed_seeds(seeds, SEED_BLOCK):
        torch.manual_seed(seed)
        _, recorded = _gated_model(graph).double()(torch.randint(0, BASE["vocab"], (BATCH, SEQ)), record=True)
        rms.append(float(recorded["read"][0].pow(2).mean().sqrt()))
    return float(np.mean(rms))


def _predicted_read(graph):
    return step_constants(_gated_model(graph), ADAM, batch=BATCH, seq_len=SEQ,
                          betas=DEFAULT_BETAS).forward["read"][0].rms


def test_offset_and_gain_carry_the_gate_mean_into_a_read_of_copies(monkeypatch):
    """Predicted against executed read RMS (width 4x, 8 seeds; budget 5%: the gate's Gaussian pre-activation at
    finite width). Mutants: an offset whose output's mean is read at half misses; a gain that derives no along is
    refused."""
    graph = _gated_read()
    measured = _read_rms(graph)
    assert _predicted_read(graph) == pytest.approx(measured, rel=0.05)
    offset = type(PRIMITIVES["offset"])
    rule = offset.first_step

    def halved(self, op, xs, y, sc):
        out = rule(self, op, xs, y, sc)
        return dataclasses.replace(out, along=dataclasses.replace(out.along, mean=out.along.mean / 2))
    monkeypatch.setattr(offset, "first_step", halved)
    assert _predicted_read(graph) != pytest.approx(measured, rel=0.05)
    monkeypatch.undo()
    gain = type(PRIMITIVES["gain"])
    gain_rule = gain.first_step
    monkeypatch.setattr(gain, "first_step", lambda self, op, xs, y, sc: dataclasses.replace(
        gain_rule(self, op, xs, y, sc), structured=False))
    with pytest.raises(FirstStepRefused, match="read.*correlated operands"):
        _predicted_read(graph)


def test_a_profiled_gradient_reaching_a_read_of_copies_is_refused():
    """A feature slice after the read pads its gradient (`Stat.profile`): the mix declares no map of it."""
    g = Graph()
    vocab, d, n, x = _copies(g)
    gate = g.act(g.linear(g.norm(x, "xh", gain=False), (n,), "W_pre"), "sigmoid", name="A")
    read = g.mix(gate, x, n, "read")
    kept = g.slice(read, (g.dim("half", width=1),), "kept", select={0: (Fraction(0), Fraction(1, 2))})
    g.loss(g.linear(kept, vocab, "head"))
    derivation = derive_for(g, ADAM, init_independent_of=("depth",))
    model = GraphModel(g, derivation, parameterize(derivation, ADAM), Shape(BASE, _ratios_of({"width": 1}), {}))
    with pytest.raises(UnsupportedFirstStepError, match="mix.*declares no map of a gradient's per-coordinate scale"):
        step_constants(model, ADAM, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS)


def _undeclared_copies(g, through):
    """Copies through a feature slice or concat, which derive no along."""
    vocab, d, n, x = _copies(g)
    if through == "slice":
        return vocab, d, n, g.slice(x, (n, g.dim("half", width=1)), "kept", select={1: (Fraction(0), Fraction(1, 2))})
    other = g.expand(g.linear(g.tensors["tokens"], d, "embed2"), (n, d), "copies2", new=(0,))
    return vocab, d, n, g.concat([x, other], (n, g.dim("joined", width=1)), "kept")


@pytest.mark.parametrize("through", ["slice", "concat"])
def test_copies_through_an_undeclared_op_are_refused_at_a_read_of_the_streams(through):
    g = Graph()
    vocab, d, n, kept = _undeclared_copies(g, through)
    gate = g.act(g.linear(g.norm(kept, "xh", gain=False), (n,), "W_pre"), "sigmoid", name="A")
    g.loss(g.linear(g.norm(g.mix(gate, kept, n, "read"), "ln", gain=False), vocab, "head"))
    with pytest.raises(FirstStepRefused, match="reads the entries of kept along n.*correlated operands"):
        _step(g, ADAM)


@pytest.mark.parametrize("downstream_norm", [False, True])
def test_copies_through_a_concat_refuse_a_non_entrywise_step(downstream_norm):
    g = Graph()
    vocab, d, n, kept = _undeclared_copies(g, "concat")
    read = g.linear(g.norm(kept, "xh", gain=False), d, "W_read")
    if downstream_norm:
        read = g.norm(read, "ln", gain=False)
    g.loss(g.linear(read, vocab, "head"))
    with pytest.raises(UnsupportedFirstStepError, match="input entries may be correlated along fixed axes.*not entrywise"):
        _step(g, MUON)


def test_feature_concat_preserves_empty_lost_moments_and_explains_unsupported_ones():
    _, d, n, kept = _undeclared_copies(Graph(), "concat")
    sc = _local({n: 4, d: 8, kept.dims[-1]: 16})
    signal = Stat(1.0, along=Along(0.0))
    backward = PRIMITIVES["concat"].first_step(kept.producer, [signal, signal], None, sc).backward
    assert all(part.lost.empty for part in backward(signal))
    lost = Projection(Lost(), np.eye(4), np.ones((4, 4)), np.ones((4, 1))).normalised(0.5, 16, ("norm", 0))
    for part in backward(dataclasses.replace(signal, lost=lost)):
        assert part.lost is None
        assert part.lost_reason == "feature concat does not transport lost directions onto its parts"


def _step(graph, optimizer, base=BASE):
    derivation = derive_for(graph, optimizer, init_independent_of=("depth",))
    model = GraphModel(graph, derivation, parameterize(derivation, optimizer),
                       Shape(base, _ratios_of({"width": 1}), {}))
    return step_constants(model, optimizer, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS)


@pytest.mark.parametrize("case", ["summed_sigmoids", "summed_sigmoids_shifted"])
@pytest.mark.parametrize("name", ["sgd", "adam"])
def test_shared_nonlinear_summands_refuse_normalisation_orthogonality(case, name):
    with pytest.raises(UnsupportedFirstStepError, match=r"op kind 'add'.*lost directions for shared summands "
                       r"are not derived \(summand freshness is not established\)$"):
        _predict(case, name)


@pytest.mark.parametrize("name", ["sgd", "adam"])
def test_fresh_summands_carry_normalisation_orthogonality_with_nonzero_mean(name):
    case = "summed_fresh"
    assert _misses(case, name, _predict(case, name)) == []


def test_a_shifted_activation_input_matches_the_executed_step():
    """A shifted activation input keeps independent entries, so Muon is not refused."""
    assert _misses("offset_act", "muon", _predict("offset_act", "muon")) == []


@pytest.mark.parametrize("case", ["offset_act"])
def test_graphs_without_correlated_streams_keep_their_muon_constants(monkeypatch, case):
    """Without copies along a fixed axis the along changes nothing for Muon: the constants equal those with the law
    guard switched off, and nothing is refused."""
    predicted = {key: step.gain for key, step in _predict(case, "muon").params.items()}
    monkeypatch.setattr(step_constants_module, "_law_entries", lambda op, law, entrywise: None)
    assert predicted == {key: step.gain for key, step in _predict(case, "muon").params.items()}


def test_heads_repeated_along_a_fixed_axis_refuse_a_step_that_is_not_entrywise():
    """Copies along fixed heads are correlated entries, on which Muon's step is not read (a deliberate tightening: the
    independent reading measured W_o 1.03, W_v 0.83)."""
    with pytest.raises(UnsupportedFirstStepError, match="may be correlated along fixed axes.*not entrywise"):
        _predict("gqa_fixed", "muon")


def _shifted_logits():
    """Sinkhorn logits with a mean every entry shares: a shifted linear regrouped into the matrix."""
    g = Graph()
    vocab, d, n, x = _copies(g)
    flat = g.offset(g.linear(g.norm(x, "xh", gain=False), (g.dim("nn"),), "W_res"), "shift", value=3.0)
    mixing = g.sinkhorn(g.reshape(flat, (n, n), "square"), n, n, "B")
    g.loss(g.linear(g.mix(mixing, x, n, "mixed"), vocab, "head"))
    return g


def test_sinkhorn_reads_its_logits_fluctuation_about_their_mean():
    """The shared mean cancels in the row normalisation: the quadrature reads the fluctuation RMS (predicted against
    executed B RMS, 8 seeds, budget 2%); a mean not derived is refused, not read as zero."""
    graph, base = _shifted_logits(), {**BASE, "nn": 16}
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    measured = []
    for seed in hashed_seeds(8, SEED_BLOCK):
        torch.manual_seed(seed)
        model = GraphModel(graph, derivation, parameterize(derivation, ADAM), Shape(base, _ratios_of({"width": 1}), {}))
        _, recorded = model.double()(torch.randint(0, BASE["vocab"], (BATCH, SEQ)), record=True)
        measured.append(float(recorded["B"][0].pow(2).mean()))
    assert _step(graph, ADAM, base).forward["B"][0].rms == pytest.approx(np.sqrt(np.mean(measured)), rel=0.02)
    op = graph.tensors["B"].producer
    with pytest.raises(UnsupportedFirstStepError, match="sinkhorn.*mean not derived"):
        PRIMITIVES["sinkhorn"].first_step(op, [Stat(1.0, along=Along())], None, None)


def _at_mean(monkeypatch):
    """Mutant: the normalisation reads a statistic of per-use factors or atoms at its mean (the rule before the latent
    reading)."""
    norm = PRIMITIVES["norm"]
    rule = type(norm).first_step
    monkeypatch.setattr(type(norm), "first_step", lambda self, op, xs, y, sc: rule(
        self, op, [dataclasses.replace(x, gated=False, atom=None) for x in xs], y, sc))


POSITIVE = r"a per-use factor not shown to stay away from 0"
# per-use gates whose op keeps them positive (sigmoid), on four or two streams, a shifted read of tanh copies, a bias
# of nonzero init after the read, a Sinkhorn mixing beside a write: conditioned on the latent, derived
DERIVED_GATED = ("written_whole", "written_two", "written_per_stream", "shifted_read_tanh", "bias_before_norm",
                 "mixed_biased_written", "gated_experts")
# Vanishing or sign-changing gates, random init shared by every use, and missing moments after the latent.
REFUSED_GATED = {**{case: POSITIVE for case in ("written_tanh", "written_tanh_two", "written_relu",
                                                "written_relu_scaled", "written_shifted_gaussian", "tanh_read",
                                                "lin_read", "gqa_growing", "parallel_block",
                                                *(f"written_tanh_{op}" for op in THROUGH))},
                 "written_tanh_biased": "a random draw shared by every use",
                 **{case: LOST_DIRECTIONS for case in ("nested_sum", "nested_sum_negative")},
                 "relu_read": r"its entries have an atom"}


@pytest.mark.parametrize("case", DERIVED_GATED)
@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_a_statistic_of_positive_per_use_factors_is_derived_from_the_latent(case, name):
    """Gates kept positive by their op weigh the streams or a read of copies: the normalisation's statistic varies per
    use, read conditioned on the gates' latent, every gain within budget of the executed step."""
    predicted = _predict(case, name)
    assert LATENT_QUADRATURE in predicted.stated
    assert all(0 <= step.quadrature_error <= TOLERANCE for step in predicted.params.values())
    assert _misses(case, name, predicted) == []


@pytest.mark.parametrize("case", REFUSED_GATED)
def test_a_statistic_of_per_use_factors_outside_the_latent_is_refused(case):
    """Gates that can vanish or change sign let the conditioned statistic reach 0 (its inverse moments are not
    bounded); elsewhere a rule after the latent refuses its own reading."""
    for name in ("sgd", "adam"):
        with pytest.raises(UnsupportedFirstStepError, match=REFUSED_GATED[case]):
            _predict(case, name)


@pytest.mark.parametrize(("case", "site"), [("gelu_read", ("act", "post")), ("shifted_read", ("offset", "shift")),
                                            ("shifted_read_negative", ("offset", "shift"))])
def test_an_underived_transport_after_a_conditioned_read_is_stated(case, site):
    result = _predict(case, "adam")
    assert LATENT_QUADRATURE in result.stated
    assert LOST_DIRECTIONS_DROPPED in result.stated
    assert any(site in sites for sites in result.lost_drops.values())


@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_a_constant_init_gate_gain_behind_negligible_eps_matches_execution(name):
    predicted = _predict("written_gained", name)
    assert LATENT_QUADRATURE in predicted.stated
    assert predicted.forward["alpha"][0].rms == pytest.approx(0.25 * predicted.forward["W_post"][0].rms)
    law = predicted.params[("alpha", 0)].law
    assert law.mean == law.mean_sd == 0.0 < law.grad_f2()
    assert POPULATION_NEGLIGIBLE_RADIAL in predicted.stated
    assert _measured("written_gained", name)[("alpha", 0)].mean() > 0.0
    assert _misses("written_gained", name, predicted) == []


@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_a_random_parameter_on_latent_values_is_refused(name):
    with pytest.raises(UnsupportedFirstStepError, match="a random draw shared by every use"):
        _predict("written_random_bias", name)


@pytest.mark.parametrize("name", ["sgd", "adam"])
def test_the_latent_reading_matches_sharpened_gates_where_the_at_mean_reading_misses(name):
    """Conditioning resolves the sharpened gates' direction and matches execution."""
    assert _misses("written_sharp", name, _predict("written_sharp", name, 8, 16), None, 8, 16) == []


@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_the_at_mean_reading_misses_the_sharpened_gate_step(name):
    """On a draw of small gates, substituting the population power misses even with the exact copy projector."""
    from tensor_engine.constants import act_rms

    graph = Graph()
    n, d = graph.dim("n"), graph.dim("d", width=1)
    gates = graph.act(graph.input("logits", n, encoding="dense"), "sigmoid", "gates")
    copies = graph.expand(gates, (n, d), "copies", new=(1,))
    norm = graph.norm(copies, "norm", gain=False, eps=0.0)
    sharp = 4.0
    logits = sharp * torch.tensor([-1.0, -0.5, -1.5, -2.0], dtype=torch.float64)
    sc = _local({n: logits.numel(), d: 8})
    normal = Stat(1.0, along=Along(0.0))
    conditioned = valued(act(logits, "sigmoid").numpy(), normal, sc, (n,))
    rows = dataclasses.replace(conditioned, row=frozenset(copies.dims))
    gate_rule = _latent_rule(gates, [logits.numpy()], sc)

    def covariance(rms):
        (dy,) = _back(norm, [dataclasses.replace(rows, rms=rms)], normal, sc)
        (dg,) = _back(copies, [conditioned], dy, sc)
        (dl,) = gate_rule.backward(dg)
        return dl.rms ** 2 * dl.stored_second(logits.numel())

    def execute(z):
        value = z.reshape(1, 1, -1)
        for t in (gates, copies, norm):
            op = t.producer
            value = PRIMITIVES[op.kind].run(op, [value], None, sc.ctx)
        return value.flatten()

    j = torch.autograd.functional.jacobian(execute, logits).numpy()
    actual = j.T @ j
    np.testing.assert_allclose(covariance(rows.rms), actual, rtol=1e-12)
    at_mean = covariance(act_rms("sigmoid", sharp))

    def gain(cov):
        variances = cov.diagonal()
        return variances.sum() if name == "sgd" else np.sqrt((2 / math.pi) * variances).sum()

    assert abs(gain(at_mean) / gain(actual) - 1) > BUDGET[name]


def test_a_source_read_from_gaussian_rows_carries_their_chi2_scale(monkeypatch):
    """`SCALED_ROWS`: W_post reads the embedding's i.i.d. Gaussian rows, so its outputs are Gaussian of a variance a
    chi^2_d / d scales, kurtosis 3 (1 + 2 / d) = 3.19 at d = 32: the conditioned draws have it within 2%, as the
    executed outputs over 64 seeds do; without the scale (mutant) they have a Gaussian's 3."""
    model, _ = _model("written_sharp", ADAM)
    op = model.graph.tensors["W_post"].producer
    sc = StepContext(model.ctx, batch=8, seq_len=16, tracked=frozenset())
    source, row = Stat(1.0, along=Along(0.0), row=SCALED_ROWS), Stat(1.0, row=GAUSSIAN_ROWS)
    normals = np.random.default_rng(0).standard_normal((20000, 5))

    def kurtosis(stat):
        values = np.concatenate([Latent({0: 0}, 4, {"e": 4}, z, np.zeros(4)).condition(0, op, [row], stat, sc,
                                                                                         "e").value for z in normals])
        return float(np.mean(values ** 4) / np.mean(values ** 2) ** 2)
    executed = []
    for seed in hashed_seeds(64, SEED_BLOCK):
        torch.manual_seed(seed)
        _, recorded = _model("written_sharp", ADAM)[0].double()(torch.randint(0, BASE["vocab"], (8, 16)), record=True)
        executed.append(recorded["W_post"][0].detach().numpy().ravel())
    executed = np.concatenate(executed)
    measured = float(np.mean(executed ** 4) / np.mean(executed ** 2) ** 2)
    assert kurtosis(source) == pytest.approx(3 * (1 + 2 / BASE["d"]), rel=0.02)
    assert measured == pytest.approx(3 * (1 + 2 / BASE["d"]), rel=0.02)
    assert kurtosis(dataclasses.replace(source, row=GAUSSIAN_ROWS)) == pytest.approx(3.0, rel=0.02)


@pytest.mark.parametrize("shared", [False, True])
def test_mixed_law_reads_k_uses_of_independent_or_shared_draws(shared):
    """Draw groups (`latent.GROUP`) of a two-point signal scale (0.5, 1.5), 8 uses of Gaussian signals and inputs: the
    mixed law's E ||G||_F^2 is the draws' mean exactly; its sign gain matches Monte Carlo of the uses' process, the
    scale independent per use or shared by every use (one per group)."""
    k, size, group = 8, 4, latent_module.GROUP

    def law(scale):
        x = Stat(1.0)
        return GradientLaw(size, dense_columns(size, k, x), 1.0, Stat(scale), k, True, x)
    rng = np.random.default_rng(1)
    draws = np.tile((0.5, 1.5), (128, 1)).reshape(256, 1) if shared else rng.choice((0.5, 1.5), size=(256, group))
    laws = [law(float(scale)) for row in draws for scale in np.broadcast_to(row, group)]
    mixed = mixed_law(laws)
    sampled_scales = rng.choice((0.5, 1.5), size=(400000, 1 if shared else k))
    sampled = float(np.abs((sampled_scales * rng.standard_normal((400000, k))
                            * rng.standard_normal((400000, k))).sum(1)).mean())
    assert mixed.grad_f2() == pytest.approx(np.mean([law.grad_f2() for law in laws]), rel=1e-12)
    assert mixed.grad_l1() / size ** 2 == pytest.approx(sampled, rel=0.02)


def test_mixed_law_keeps_the_variance_of_each_repeated_signal_row():
    k, repeats = 8, 3
    variances = np.array([0.5, 1.5])
    x = Stat(1.0, abs_mean=1.0, kurt=1.0)
    delta = Stat(1.0, kurt=3 * np.mean(variances ** 2), along=Along(0.0, np.diag(variances)))
    law = GradientLaw(repeats * len(variances), dense_columns(1, k, x), 1.0, delta, k, x=x, row_repeats=repeats)
    mixed = mixed_law([law] * GROUP)
    assert mixed.grad_f2() == pytest.approx(repeats * k * variances.sum(), rel=1e-12)
    assert mixed.grad_l1() == pytest.approx(repeats * np.sqrt(2 * k * variances / math.pi).sum(), rel=1e-12)


@pytest.mark.parametrize("stage", ["pilot", "fresh"])
def test_a_quadrature_standard_error_that_is_not_a_number_is_refused(monkeypatch, stage):
    """A NaN standard error (a replica's gain not finite) is not within the tolerance: refused, after a finite one, at
    the pilot's scramblings or only at the fresh ones read after it."""
    quadrature, calls = latent_module._quadrature, []

    def last_nan(draws, replicas):
        entries, laws, errors = quadrature(draws, replicas)
        calls.append(stage)
        if stage == "pilot" or len(calls) == 2:
            errors = {**errors, list(errors)[-1]: math.nan}
        return entries, laws, errors
    monkeypatch.setattr(latent_module, "_quadrature", last_nan)
    monkeypatch.setattr(latent_module, "MAX_POINTS", latent_module.POINTS)
    with pytest.raises(FirstStepRefused, match="standard error nan"):
        _predict("written_whole", "adam")
    assert len(calls) == (1 if stage == "pilot" else 2)


@pytest.mark.parametrize(("k", "effective", "kurt"), [(2, 0.5, 3.0), (8, 2.0, 3.0), (8, 8.78, 5.0), (128, 405.0, 3.0)])
def test_a_degenerate_latent_reproduces_the_at_mean_rule(k, effective, kurt):
    """Every draw the same law (a latent that changes nothing): the mixed law's sign and SGD gains are the at-mean
    closed form's (`gamma_root_var` at K_eff uses, `_noise_f2`), whatever the uses' coherent excess K_eff - K."""
    x = Stat(1.0, kurt=kurt)
    law = GradientLaw(4, dense_columns(4, k, x), 1.0, Stat(1.0), k, True, x,
                      coherence=Coherence(effective, 1.0, 1.0, batch=2))
    mixed = mixed_law([law] * (8 * latent_module.GROUP))
    assert mixed.effective_uses == pytest.approx(law.effective_uses, rel=1e-12)
    assert mixed.grad_l1() == pytest.approx(law.grad_l1(), rel=1e-11)
    assert mixed.grad_f2() == pytest.approx(law.grad_f2(), rel=1e-12)


def test_function_space_readings_average_each_draws_own_over_the_latent():
    """Two parameters whose uses' coherence (shared ratio, sign action, template) and Jacobian sharing differ across the
    latent's draws, at equal gradient energies: the function-space energy is the draws' energy-weighted average of each
    draw's own (its factors are nonlinear: 1 + s^2 (R - 1), template overlaps, s s'), which the reading at the draws'
    weighted coherence misses."""
    from tensor_engine.calculus import Elementwise
    from tensor_engine.step_constants import StepConstants, _Entry
    from tensor_engine.use_kernels import Block
    k, size, t, n = 8, 4, 4, 2 * latent_module.GROUP
    rng = np.random.default_rng(0)
    x = Stat(1.0)
    scales, shares = rng.uniform(0.5, 1.5, n), rng.uniform(0.2, 1.0, (2, n))

    def entry(scale, share):
        a = rng.standard_normal((t, t))
        block = Block(a @ a.T / t + np.eye(t), np.zeros((t, t)), 2)
        coherence = Coherence(k, rng.uniform(0.05, 0.5), rng.uniform(1.0, 5.0), batch=2, template=block, sm=block)
        law = GradientLaw(size, dense_columns(size, k, x), 1.0, Stat(scale), k, True, x, coherence=coherence)
        return _Entry(None, law, Elementwise(), DEFAULT_BETAS, 1.0, False, rng.uniform(0.5, 2.0), True, share, 1.0,
                      False)

    def mixed(draws):
        weights = latent_module._weights([e.law for e in draws])
        return dataclasses.replace(draws[0], law=mixed_law([e.law for e in draws]), draws=tuple(zip(weights, draws)))
    entries = {(name, 0): mixed([entry(scale, share) for scale, share in zip(scales, row)])
               for name, row in zip("pq", shares)}
    steps = {key: e.step(key, e.law, None) for key, e in entries.items()}

    def energy(params):
        sc = StepConstants(params, loss_gradient_ms=1e-3, batch=2, seq_len=t, classes=16, betas=DEFAULT_BETAS,
                           loss_rows=2 * t)
        return sc.function_space()["rms"] ** 2
    weights = [w for w, _ in steps[("p", 0)].drawn]
    per_draw = sum(w * energy({key: step.drawn[d][1] for key, step in steps.items()}) for d, w in enumerate(weights))
    assert energy(steps) == pytest.approx(per_draw, rel=1e-12)
    blended = energy({key: dataclasses.replace(step, drawn=()) for key, step in steps.items()})
    assert abs(blended / per_draw - 1.0) > 0.01


def test_a_cotangent_the_executed_jacobian_annihilates_has_exactly_no_energy():
    """The executed Jacobian zeros a cotangent constant along Sinkhorn's sources and retains energy off its null space."""
    jacobian = _sinkhorn_jacobian(20, 1e-6)
    constant = np.kron(np.eye(4), np.ones((4, 4)))      # each row's cotangent alike along its sources
    g = Stat(1.0, along=Along(0.0, constant))

    def through(cotangent):
        projected = latent_module._project_cotangent(SINKHORN_OP, cotangent, jacobian, _sinkhorn_jacobian(20, 0.0))
        return latent_module._through(g, cotangent, jacobian, *projected)
    assert through(constant).rms == 0.0
    noise = np.random.default_rng(1).standard_normal((16, 16))
    perturbed = constant * (1.0 + 3.0 * np.finfo(float).eps * (noise + noise.T) / 2)     # its own rounding
    assert through(perturbed).rms == 0.0
    near = constant + 1e-6 * np.eye(16)
    assert through(near).rms > 0.0


SINKHORN_OP = SimpleNamespace(kind="sinkhorn", attrs={})


def _sinkhorn_jacobian(iters, eps):
    logits = torch.tensor(np.random.default_rng(0).standard_normal((4, 4)))
    jacobian = torch.autograd.functional.jacobian(lambda z: sinkhorn(z, iters, eps).reshape(-1), logits)
    return jacobian.reshape(16, 16).numpy()


@pytest.mark.parametrize(("iters", "eps", "carried"), [(1, 1e-3, True), (1, 1e-6, True), (1, 1e-7, True),
                                                       (1, 1e-8, False), (1, 1e-9, False), (20, 1e-3, False),
                                                       (20, 5e-2, False)])
def test_a_gradient_carried_by_eps_alone_is_refused_wherever_it_exceeds_rounding(iters, eps, carried):
    """One Sinkhorn iteration's last (column) normalisation annihilates a cotangent constant along each column's rows
    exactly at eps = 0 and up to an O(eps) gradient at eps (~2 eps^2 of its terms' energy at this draw): a gradient of
    eps alone, refused wherever it exceeds the rounding bound gamma_n, at every eps above ~6e-8, not only where it
    straddles it; below, a rounding (exactly 0); so is the reverse. Twenty iterations annihilate it to rounding at any
    of these eps."""
    constant = np.kron(np.ones((4, 4)), np.eye(4))
    run = lambda: latent_module._project_cotangent(SINKHORN_OP, constant, _sinkhorn_jacobian(iters, eps),
                                                   _sinkhorn_jacobian(iters, 0.0))[1]
    if carried:
        with pytest.raises(UnsupportedFirstStepError, match="carried by its eps alone"):
            run()
    else:
        assert run().all()
    if carried:     # the reverse: annihilated with eps only
        with pytest.raises(UnsupportedFirstStepError, match="carried by its eps alone"):
            latent_module._project_cotangent(SINKHORN_OP, constant, _sinkhorn_jacobian(iters, 0.0),
                                             _sinkhorn_jacobian(iters, eps))
    with pytest.raises(UnsupportedFirstStepError, match="not finite"):       # eps = 0 undefined: undecided
        latent_module._project_cotangent(SINKHORN_OP, constant, _sinkhorn_jacobian(iters, eps), np.full((16, 16), np.nan))
    off = constant + np.eye(16)         # a cotangent off the null space: read whatever its size, no rounding test
    _, zero = latent_module._project_cotangent(SINKHORN_OP, off, _sinkhorn_jacobian(iters, eps),
                                               _sinkhorn_jacobian(iters, 0.0))
    assert not zero.any()


def test_a_near_constant_value_is_checked_to_its_own_rounding():
    """Values executed together whose fluctuations' use correlations differ: refused where the difference exceeds
    `latent.ROUNDING` over each one's fluctuation share 1 - m^2 (also for a near-constant value, 1 - m^2 = 1e-5), read
    alike where it is within; a value whose share leaves its correlation unresolved (1e-9) is read as constant (its raw
    correlation within 2e-9 of 1); tuples of unequal length differ."""
    op = SimpleNamespace(kind="mul", attrs={})

    def value(m2, rho):
        return Stat(1.0, rho=m2 + (1.0 - m2) * rho, along=Along(math.sqrt(m2)))
    assert latent_module._fluctuating(op, [value(0.0, 0.3), value(1.0 - 1e-5, 0.3 + 0.5e-4)]).rho == pytest.approx(0.3)
    with pytest.raises(UnsupportedFirstStepError, match="use correlations differ"):
        latent_module._fluctuating(op, [value(0.0, 0.3), value(1.0 - 1e-5, 0.4)])
    assert latent_module._fluctuating(op, [value(0.0, 0.3), value(1.0 - 1e-9, 0.9)]).rho == pytest.approx(0.3)
    assert latent_module._fluctuating(op, [value(1.0 - 1e-9, 0.3), value(1.0, 0.3)]).rho == 1.0
    assert not latent_module._close((1.0, 2.0), (1.0,), 1.0)


@pytest.mark.parametrize("case", ["written_read", "written_read_copy", "near_copies_0.1", "near_copies_0.01",
                                  "scaled_copies"])
@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_a_normalised_read_of_streams_matches_the_executed_gate_step(monkeypatch, case, name):
    """Gate gains reflect the direction removed by the normalised read, including on exact and near copies."""
    exact_reads = {"written_read": {"read"}, "scaled_copies": {"collapse", "mixed"}}.get(case, set())
    seen = set()
    original = mix_module.mixed_stream

    def checked_mix(sc, op, *args):
        out, backward = original(sc, op, *args)
        if op.output.name not in exact_reads:
            return out, backward

        def back(g):
            dw, dx = backward(g)
            # annihilated up to the composed second moments' rounding (`PREDICTED_ZERO`, against the values' gradient)
            assert dw.rms <= PREDICTED_ZERO * dx.rms, op.output.name
            seen.add(op.output.name)
            return dw, dx

        return out, back

    with monkeypatch.context() as check:
        check.setattr(mix_module, "mixed_stream", checked_mix)
        predicted = _predict(case, name)
    assert seen == exact_reads
    cancellations = {"written_read": ("W_pre", "S_pre", "W_post", "S_post"),
                     "scaled_copies": ("W_res", "S_res", "W_head_pre", "S_head_pre")}
    assert _misses(case, name, predicted, cancellations=tuple((p, 0) for p in cancellations.get(case, ()))) == []
    if case == "scaled_copies":
        _drop_mix_moments(monkeypatch, "lost", lambda op: op.output.name == "mixed")
        kind = "mix"
    else:
        expand = type(PRIMITIVES["expand"])
        first_step = expand.first_step

        def drop_moments(self, op, xs, y, sc):
            rule = first_step(self, op, xs, y, sc)
            if op.output.name == "Cx":
                return dataclasses.replace(rule, backward=lambda g: rule.backward(dataclasses.replace(g, lost=None)))
            return rule

        monkeypatch.setattr(expand, "first_step", drop_moments)
        kind = "expand"
    with pytest.raises(UnsupportedFirstStepError, match=rf"op kind '{kind}'.*{LOST_DIRECTIONS}"):
        _predict(case, name)


@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_reading_mix_values_as_independent_misses_near_copies(monkeypatch, name):
    """Reading the values' gradient as independent misses the write gate's small step on near copies."""
    original = mix_module.mixed_stream

    def independent(*args):
        out, backward = original(*args)

        def back(g):
            dw, dx = backward(g)
            return dw, dataclasses.replace(dx, lost=Lost())

        return out, back

    monkeypatch.setattr(mix_module, "mixed_stream", independent)
    case = "near_copies_0.01"
    assert _misses(case, name, _predict(case, name), ("W_post",))


@pytest.mark.parametrize("eps", [1e-3, 1e-6])
def test_a_sinkhorn_gradient_carried_by_eps_alone_is_refused_in_a_stack(eps):
    """A one-iteration Sinkhorn mixing copies beside a gated write, normalised whole: its cotangent, constant along the
    copies, is annihilated at eps = 0 and kept only by its eps (W_res0 2.38x / S_res0 2.65x of executed at eps 1e-3
    in `multi_stream` when read; at eps 1e-6 it straddled the rounding bound): refused at every eps above rounding."""
    case = f"mixed_biased_written_iters1_{eps:g}"
    CASES[case] = (lambda: _mixed_biased_written(iters=1, eps=eps), BASE, {})
    with pytest.raises(UnsupportedFirstStepError, match="carried by its eps alone"):
        _predict(case, "adam")


def test_values_of_sources_with_different_use_correlations_are_refused():
    """An op executed on two values whose fluctuations' use correlations differ (one source reads a component every use
    shares, the other per-use draws) refuses; with both per-use (equal correlations, different means) it derives
    within budget of the executed step."""
    with pytest.raises(UnsupportedFirstStepError, match="fluctuations' use correlations differ"):
        _predict("two_sources_shared", "adam")
    predicted = _predict("two_sources", "adam")
    assert LATENT_QUADRATURE in predicted.stated
    assert _misses("two_sources", "adam", predicted) == []


def test_a_fixed_size_output_after_the_gated_statistic_is_no_latent_source(monkeypatch):
    """A scale of the logits after the head: the head's output is fixed-size and consumed, but not upstream of the
    gated norm, so the latent's only source is W_post (the head as a source refused at the scale); every gain within
    budget of the executed step."""
    found, sources = [], latent_module.sources

    def recorded(instances, ctx, gated):
        latent = sources(instances, ctx, gated)
        found.append({instances[i][0].output.name for i in latent.sources})
        return latent
    monkeypatch.setattr(latent_module, "sources", recorded)
    predicted = _predict("capped", "adam")
    assert found and all(names == {"W_post"} for names in found)
    assert _misses("capped", "adam", predicted) == []


def test_a_quadrature_standard_error_above_its_tolerance_is_refused(monkeypatch):
    """The quadrature doubles its points up to `MAX_POINTS`, then refuses a gain whose standard error stays above the
    tolerance (here one no finite sample meets): refused after one doubling."""
    monkeypatch.setattr(latent_module, "TOLERANCE", 1e-9)
    monkeypatch.setattr(latent_module, "MAX_POINTS", 2 * latent_module.POINTS)
    with pytest.raises(FirstStepRefused, match=rf"standard error .* at {latent_module.REPLICAS} x "
                                               rf"{2 * latent_module.POINTS} draw groups exceeds 1e-09"):
        _predict("written_whole", "adam")


def test_latent_partial_zero_requires_every_live_gain_to_be_unresolved():
    sc = _local({})
    live, partial = ("live", 0), ("partial", 0)
    op = SimpleNamespace(kind="test", attrs={})

    def entry(gain, along=Along(0.0)):
        delta = Stat(math.sqrt(gain / 2), along=along)
        law = GradientLaw(2, (Column(1, 1.0, 1.0),), 1.0, delta, 1.0)
        return _Entry(op, law, SGD.transform, DEFAULT_BETAS, 1.0, False, 1.0, False, 1.0, 1.0, False)

    large, residue = entry(1.0), entry(PREDICTED_ZERO / 2, Along(0.0, np.diag([0.0, 2.0])))
    draws = [SimpleNamespace(entries=entries, sc=sc)
             for entries in ({live: large}, {live: large, partial: residue})]
    entries = latent_module._entries(draws)
    assert entries[live] == [large, large]
    assert len(entries[partial]) == len(draws)
    for e in entries[partial]:
        step_constants_module._law_entries(e.op, e.law, e.transform.entrywise)
        assert e.step(partial, e.law, sc).gain == e.law.nonzero() == 0.0
    assert LATENT_ROUNDING in sc.stated
    draws.append(SimpleNamespace(entries={live: large, partial: entry(2 * PREDICTED_ZERO)}, sc=sc))
    with pytest.raises(FirstStepRefused, match="^partial: a gradient that vanishes at some of the latent's draws only$"):
        latent_module._entries(draws)


@pytest.mark.parametrize("name", ["sgd", "adam"])
def test_gates_whose_inputs_share_a_component_across_uses_derive_within_budget(name):
    """The gates' inputs share the shift's direction, so their pre-activations share W_post (shift) at every use: read
    as independent draws per use Adam's W_post was 1.32x of measured; drawn in groups of `latent.GROUP` per-use draws
    sharing the common part, it derives within budget (1.004x at 1024 seeds: the slow test below). The head misses
    at-mean as well (a normalised input of nonzero mean), so only the gates are compared."""
    predicted = _predict("written_shared", name, 8, 16)
    assert 0 < max(predicted.quadrature_error.values()) <= TOLERANCE
    assert _misses("written_shared", name, predicted, {"W_post", "S_post"}, 8, 16) == []


@pytest.mark.slow
def test_a_shared_gate_source_matches_the_executed_step_at_many_seeds():
    """`written_shared` under Adam at 1024 seeds (relative SE 1.1%): the latent reading over 8 -> 64 groups of 8
    per-use draws sharing a common draw (the root jackknifed per group, each draw's coherent excess at the amplitude
    product) puts W_post at 1.004x and S_post at 1.005x of measured, within 15% + 2 SE (round 2's two-level Gamma match
    was 1.18x)."""
    predicted = _predict("written_shared", "adam", 8, 16)
    assert _misses("written_shared", "adam", predicted, {"W_post", "S_post"}, 8, 16, 1024) == []


def test_mixed_law_reads_a_shared_sigmoid_gate_scale():
    """The shared level is integrated over the draws, not Gamma-matched: a signal scale s = sigmoid'(4 z), z ~ N(0, 1)
    shared by every use (`written_shared`'s sharpened gate), 128 uses of Gaussian signals and inputs, against Monte
    Carlo of the uses' process (a two-level Gamma match was 13.6% high on this law)."""
    k, size, group = 128, 2, latent_module.GROUP
    s = torch.sigmoid(torch.tensor(4.0 * np.random.default_rng(0).standard_normal(4096))).numpy()
    scale = s * (1 - s) / np.sqrt(np.mean((s * (1 - s)) ** 2))

    def law(value):
        x = Stat(1.0)
        return GradientLaw(size, dense_columns(size, k, x), 1.0, Stat(value), k, True, x)
    mixed = mixed_law([law(float(v)) for v in scale for _ in range(group)])
    rng = np.random.default_rng(2)
    sampled = float(np.mean(scale) * np.abs((rng.standard_normal((100000, k))
                                             * rng.standard_normal((100000, k))).sum(1)).mean())
    assert mixed.grad_l1() / size ** 2 == pytest.approx(sampled, rel=0.01)


def test_the_mixed_streams_fluctuation_correlations_are_correlations(monkeypatch):
    """The conditioned forward uses valid fluctuation correlations."""
    seen, original = [], mix_module.fluctuation

    def recorded(u, mean):
        out = original(u, mean)
        seen.append(float(np.max(np.abs(out))))
        return out
    monkeypatch.setattr(mix_module, "fluctuation", recorded)
    _predict("multi_stream", "adam")
    assert seen and max(seen) <= 1.0 + 1e-12


def test_a_vocabulary_of_two_no_longer_crashes_the_latent_reading():
    """Token collisions leave the biased write within quadrature tolerance."""
    predicted = _predict("mixed_biased_written_vocab2", "adam")
    assert LATENT_QUADRATURE in predicted.stated
    assert 0 < max(predicted.quadrature_error.values()) <= TOLERANCE


@pytest.mark.parametrize(("case", "batch", "seq"), [
    *((case, BATCH, SEQ) for case in ("written_tanh", "written_tanh_two", "tanh_read", "written_tanh_relu",
                                     "written_relu", "written_shifted_gaussian", "lin_read",
                                     "written_tanh_offset_0.05", "written_sharp")),
    ("lin_read", 8, 32), ("written_tanh_offset_0.05", 8, 16), ("written_sharp", 8, 16),
])
@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_an_at_mean_norm_cannot_supply_conditioned_directions(case, batch, seq, name, monkeypatch):
    _at_mean(monkeypatch)
    reason = (r"op kind 'act'.*lost directions are not derived \(the activation's per-use factors are unconditioned\)$"
              if case == "written_tanh_relu" else LOST_DIRECTIONS)
    with pytest.raises(UnsupportedFirstStepError, match=reason):
        _predict(case, name, batch, seq)


def _fixed_model(graph, sizes, **kwargs):
    rules = {name: Rule(name, "", ONE, ONE, ONE, ONE, role=None, plain_step=True, status=Status.STEPPED)
             for name in graph.params}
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


def test_a_private_linear_skip_shares_the_downstream_projector():
    """The skip and private linear adjoints carry one shared radial coefficient."""
    g = Graph()
    s, d, c = g.dim("s", base_size=1), g.dim("d", width=1), g.dim("c")
    dummy = g.input("dummy", s, encoding="dense")
    a = g.offset(g.bias(g.zero(dummy), "gate"), "one", value=1.0)
    v = g.input("values", (s, d), encoding="dense")
    x = g.mix(a, v, s, "read")
    y = g.add(x, g.linear(x, d, "branch"), "sum")
    z = g.norm(y, "normalized", gain=False, eps=2.0)
    g.loss(g.linear(z, c, "head"))
    n = 256
    head_std = 1e-8 / math.sqrt(n)
    m = _fixed_model(g, {"s": 1, "d": n, "c": 2}, base_std={"head": head_std, "branch": 1 / math.sqrt(n)})
    predicted = step_constants(m, SGD, betas=DEFAULT_BETAS, input_stats={"values": Stat(1.0, along=Along(0.0))})
    assert predicted.forward["one"][0].along.mean == 1.0
    assert not predicted.forward["read"][0].gated
    gate_ms = predicted.params["gate", 0].law.delta.rms ** 2
    # At m=2 the squared radial probe is 2n and its variance is scaled by (1 - 1/2)^2 / (2 + 2).
    base_ms = predicted.classes * predicted.loss_gradient_ms * head_std ** 2
    assert 4 * gate_ms / (n * base_ms) == pytest.approx(0.5, rel=1e-12, abs=0.0)


def test_two_fixed_rms_normalisations_remove_the_direction_once():
    """An epsilon-free RMSNorm is idempotent, including its derivative."""
    def energy(count):
        g = Graph()
        ids, f, v = g.dim("ids"), g.dim("f", base_size=4), g.dim("v")
        x = g.linear(g.input("tokens", ids), f, "W")
        for i in range(count):
            x = g.norm(x, f"n{i}", gain=False, eps=0.0)
        g.loss(g.linear(x, v, "head"))
        m = _fixed_model(g, {"ids": 8, "f": 4, "v": 8})
        return step_constants(m, SGD, betas=DEFAULT_BETAS).params["W", 0].law.grad_f2()

    assert energy(2) / energy(1) == pytest.approx(1.0, rel=1e-12)


def test_a_zero_summand_cannot_supply_the_copy_probe():
    """Normalising a constant offset of zero copies annihilates their scalar adjoint."""
    g = Graph()
    one, d = g.dim("one", base_size=1), g.dim("d", width=1)
    s = g.linear(g.input("id", one), one, "s", zero_init=True)
    copies = g.expand(s, (d,), "copies", new=())
    shift = g.offset(copies, "shift", value=1.0)
    y = g.norm(shift, "norm", gain=False, eps=0.0)
    sc = _local({one: 1, d: 64})
    zero = Stat(0.0, along=Along(0.0))
    ones = Stat(1.0, abs_mean=1.0, kurt=1.0, along=Along(1.0))
    normal = Stat(1.0, along=Along(0.0))
    (ds,) = _back(shift, [zero], normal, sc)
    assert ds.lost.empty
    assert _back(copies, [zero], ds, sc)[0].rms ** 2 == 64.0

    (ds,) = _back(y, [ones], normal, sc)
    (ds,) = _back(shift, [zero], ds, sc)
    assert ds.lost is None
    with pytest.raises(UnsupportedFirstStepError, match="a zero-valued summand row has no direction"):
        _back(copies, [zero], ds, sc)


@pytest.mark.parametrize("conditioned", [False, True])
@pytest.mark.parametrize("value", [None, 1.0])
def test_a_constant_lerp_refuses_the_random_weight_law(conditioned, value):
    g = Graph()
    d = g.dim("d", base_size=4) if conditioned else g.dim("d", width=1)
    a, b = (g.input(name, d, encoding="dense") for name in ("a", "b"))
    g.init_laws["w"] = "const"
    y = g.lerp(a, b, "interpolate", "w", dims=() if conditioned else (d,))
    g.params["w"].init_constant = value
    sc = _local({d: 4} if conditioned else {d: 8}, init=0.5, multiplier=2.0)
    normal = Stat(1.0, along=Along(0.0))
    with pytest.raises(FirstStepRefused, match="a nonzero constant init where the rule reads a zero-mean draw"):
        if conditioned:
            _latent_rule(y, [[1, -1, 1, -1], [1, 1, -1, -1]], sc)
        else:
            _back(y, [normal, normal], normal, sc)


def test_a_mixed_gain_keeps_the_variance_of_its_conditional_mean():
    """One use mixes gradient energies. Repeated uses average only the per-use part of their means."""
    g = Graph()
    f = g.dim("f", base_size=1)
    y = g.gain(g.input("x", f, encoding="dense"), "gain", dims=())
    sc = _local({f: 1})
    sc.population = step_constants_module.PopulationPath(1.0, 2)
    normal = Stat(1.0, along=Along(0.0), loss_kernel=sc.constant_uses())
    a, b = (_latent_rule(y, [[value]], sc).gradient(normal) for value in (1, 3))
    assert mixed_law([a, b] * (GROUP // 2)).grad_f2() == pytest.approx(46.0)

    k = 4
    a, b = (dataclasses.replace(law, uses=k, coherence=None, mean=k * law.mean) for law in (a, b))
    assert mixed_law([a, b] * (GROUP // 2)).mean_sd ** 2 == pytest.approx(16 * k)
    assert mixed_law([a] * GROUP + [b] * GROUP).mean_sd ** 2 == pytest.approx(16 * k ** 2)


@pytest.mark.parametrize("learned_norm", [False, True])
def test_a_later_rms_normalisation_annihilates_the_population_gain(learned_norm):
    """A common rescale of the gains has zero derivative on each sample."""
    g = Graph()
    d, v = g.dim("d", width=1), g.dim("v")
    x = g.input("x", d, encoding="dense")
    a = g.norm(x, "a", eps=0.0) if learned_norm else g.gain(x, "a", dims=(d,))
    g.loss(g.linear(g.norm(a, "n", gain=False, eps=0.0), v, "head"))
    m = _fixed_model(g, {"d": 32, "v": 8}).double()
    p = step_constants(m, SGD, betas=DEFAULT_BETAS)
    logits, _ = m(None, inputs={"x": torch.linspace(-1.0, 1.0, 32, dtype=torch.float64).reshape(1, 1, -1)})
    loss_fn(logits, torch.zeros(1, 1, dtype=torch.long)).backward()
    assert m.params["a__0"].grad.mean().item() == pytest.approx(0.0, abs=1e-14)
    assert p.params["a", 0].law.mean == 0.0


def test_a_binary_readout_with_repeated_inputs_uses_the_previous_closure():
    """The two uses share their embedding, even though the two target signs are independent."""
    g = Graph()
    v, d, c = g.dim("v", base_size=1), g.dim("d", width=1), g.dim("c")
    x = g.linear(g.input("tokens", v), d, "embed")
    g.loss(g.linear(x, c, "head", zero_init=True))
    m = _fixed_model(g, {"v": 1, "d": 32, "c": 2})
    law = step_constants(m, ADAM, batch=2, betas=DEFAULT_BETAS).params["head", 0].law
    assert law.corr == 1.0
    assert law.loss_hits == (2, None)
    assert law.grad_l1() == dataclasses.replace(law, loss_hits=None).grad_l1()


@pytest.mark.parametrize("along", [None, Along()])
def test_a_loss_hit_law_with_an_underived_input_mean_uses_the_previous_closure(along):
    x = Stat(1.0, along=along)
    law = GradientLaw(3, dense_columns(1, 3, x), 1.0, Stat(1.0, kurt=1.5), 3, x=x, loss_hits=(3, None))
    assert law.grad_l1() == dataclasses.replace(law, loss_hits=None).grad_l1()


def test_loss_hits_for_nearly_unit_mean_mix_neighbouring_integer_counts():
    x = Stat(1.0, kurt=1.0, along=Along(math.nextafter(1.0, 0.0)))
    n = 2.5
    law = GradientLaw(2, dense_columns(1, n, x), 1.0, Stat(1.0, kurt=1.0), n, x=x, loss_hits=(2, None))
    # Two fair target hits give E|H - 1| = 1/2; three give E|H - 3/2| = 3/4 before normalising by the signal RMS.
    assert law.grad_l1() / law.numel == pytest.approx((1 / 2 + 3 / 4) / 2 / 0.5)


@pytest.mark.parametrize("rename", [False, True])
def test_a_renamed_stream_keeps_the_copy_sums_shared_scale(rename):
    """Both layouts give the product of a Gaussian and an independent Gaussian sum."""
    g = Graph()
    v, d, c = g.dim("v"), g.dim("d", width=1), g.dim("c")
    s, t = g.dim("s", base_size=2), g.dim("t", base_size=2)
    ids = g.input("tokens", v)
    left = g.expand(g.linear(ids, d, "left"), (s, d), "left_copies", new=(0,))
    axis = t if rename else s
    if rename:
        left = g.reshape(left, (t, d), "rename")
    right = g.expand(g.linear(ids, d, "right"), (axis, d), "right_copies", new=(0,))
    g.loss(g.linear(g.mul(left, right, "product"), c, "head"))
    m = _fixed_model(g, {"v": 8, "d": 32, "c": 2, "s": 2, "t": 2}, base_std={"head": 1e-8})
    delta = step_constants(m, ADAM, betas=DEFAULT_BETAS).params["left", 0].law.delta
    assert delta.abs / delta.rms == pytest.approx(2 / math.pi, rel=1e-12)
    assert delta.kurt == pytest.approx(9.0, rel=1e-12)


def test_a_storage_identical_reshape_remaps_the_shared_axes():
    """The renamed copy sum has product-Gaussian moments for Gaussian cotangents."""
    g = Graph()
    n, renamed, d = g.dim("n"), g.dim("renamed"), g.dim("d", width=1)
    x, b = (g.input(name, d, encoding="dense") for name in ("x", "b"))
    copies = g.expand(x, (n, d), "copies", new=(0,))
    view = g.reshape(copies, (renamed, d), "view")
    factor = g.expand(b, (renamed, d), "factor", new=(0,))
    y = g.mul(view, factor, "y")
    sc = _local({n: 4, renamed: 4, d: 32})
    normal = Stat(1.0, along=Along(0.0))
    copied = dataclasses.replace(normal, along=Along(0.0, np.ones((4, 4))))
    dx, _ = _back(y, [copied, copied], normal, sc)
    (dx,) = _back(view, [copied], dx, sc)
    (dx,) = _back(copies, [normal], dx, sc)
    assert dx.abs / dx.rms == pytest.approx(2 / math.pi, rel=1e-12)
    assert dx.kurt == pytest.approx(9.0, rel=1e-12)


def test_a_fixed_weighted_sum_creates_its_own_scale_mixture():
    """Q is the row's squared weight norm at each draw."""
    g = Graph()
    s, t, d = g.dim("s", base_size=4), g.dim("t", base_size=4), g.dim("d", width=1)
    w = g.sinkhorn(g.input("logits", (s, t), encoding="dense"), s, t, "weights", eps=0.0)
    x = g.input("values", (s, d), encoding="dense")
    y = g.mix(w, x, s, "mix")
    u = np.full((4, 4), 0.25)
    ws = np.array([u] * 4 + [0.75 * np.roll(np.eye(4), i, axis=1) + 0.25 * u for i in range(4)])
    flat = ws.reshape(8, -1)
    r = np.sqrt(np.mean(flat ** 2))
    weights = Stat(r, along=Along(0.25 / r, np.cov(flat, rowvar=False, bias=True) / r ** 2))
    normal = Stat(1.0, along=Along(0.0))
    sc = _local({s: 4, t: 4, d: 32})
    q = np.array([1 / 4, 43 / 64])
    _, dx = _back(y, [dataclasses.replace(weights, fixed_samples=flat), normal], normal, sc)
    assert dx.abs / dx.rms == pytest.approx(math.sqrt(2 / math.pi) * np.sqrt(q).mean() / np.sqrt(q.mean()))
    assert dx.kurt == pytest.approx(3 * (q ** 2).mean() / q.mean() ** 2)

    for matrix in (ws[0], ws[-1]):
        conditioned = valued(matrix.ravel(), normal, sc, (s, t))
        _, dx = _back(y, [conditioned, normal], normal, sc)
        assert dx.rms ** 2 == pytest.approx(np.square(matrix).sum(axis=1).mean())
        assert dx.abs / dx.rms == pytest.approx(math.sqrt(2 / math.pi))
        assert dx.kurt == pytest.approx(3.0)

    _, dx = _back(y, [weights, normal], normal, sc)
    assert dx.abs / dx.rms == pytest.approx(math.sqrt(2 / math.pi))
    assert dx.kurt == 3.0
    assert mix_module.WEIGHTED_SCALE_AT_MEAN in sc.stated


@pytest.mark.parametrize("eps", [0.0, 1 / 1023])
def test_a_mix_weight_probe_keeps_a_resolved_radial_gradient(eps):
    """A representable nonzero epsilon share survives the contraction's rounding bound."""
    g = Graph()
    n, d = g.dim("n", base_size=16), g.dim("d", width=1)
    sc = _local({n: 16, d: 64})
    w = g.sinkhorn(g.input("scores", (n, n), encoding="dense"), n, n, "w", eps=0.0)
    x = g.expand(g.input("row", d, encoding="dense"), (n, d), "x", new=(0,))
    y = g.mix(w, x, n, "y")
    z = g.norm(y, "z", gain=False, over=(d,), eps=eps)
    rows = Stat(1.0, along=Along(0.0, np.ones((16, 16))), row=frozenset({d}))
    normal = Stat(1.0, along=Along(0.0))
    weights = valued(np.full((16, 16), 1 / 16), normal, sc, (n, n))
    (dy,) = _back(z, [rows], normal, sc)
    dw, _ = _back(y, [weights, rows], dy, sc)
    expected = 64 * eps ** 2 / (1 + eps) ** 3
    assert dw.rms ** 2 == pytest.approx(expected, rel=1e-9, abs=1e-12 if eps else 0.0)


def test_an_activation_marks_an_atom_at_its_zero_pieces():
    """relu is 0 on a half-line (`Activation.zero_pieces`): its Gaussian mass 1/2 joins an input atom's; other
    activations move an input atom to f(its value), an atom known to sit at 0 to the floor f(0)^2 (one at an unknown
    constant, e.g. a linear map of a shifted atom, to floor 0); no activation clears per-use factors (`Stat.gated`
    inherited)."""
    g = Graph()
    x = g.input("x", g.dim("d", width=1))
    sc = StepContext(None, 1, 2, frozenset())
    rules = {(fn, atom): PRIMITIVES["act"].first_step(g.act(x, fn, name=f"{fn}{atom}").producer,
                                                      [Stat(1.0, along=Along(0.0), atom=atom)], None, sc)
             for fn in ("relu", "tanh", "gelu", "sigmoid") for atom in (None, PointMass(0.5, zero=True))}
    assert {(fn, atom is None): (r.atom, r.gated) for (fn, atom), r in rules.items()} == {
        ("relu", True): (PointMass(0.5, zero=True), None), ("relu", False): (PointMass(0.75, zero=True), None),
        ("tanh", True): (None, None), ("tanh", False): (PointMass(0.5, zero=True), None), ("gelu", True): (None, None),
        ("gelu", False): (PointMass(0.5, zero=True), None), ("sigmoid", True): (None, None),
        ("sigmoid", False): (PointMass(0.5, 0.25), None)}
    unknown = PRIMITIVES["act"].first_step(g.act(x, "sigmoid", name="at_c").producer,
                                           [Stat(1.0, along=Along(0.0), row_atom=PointMass(0.1))], None, sc)
    assert unknown.row_atom == PointMass(0.1)


@pytest.mark.parametrize("fn", sorted(ACTIVATIONS))
def test_the_zero_pieces_are_where_the_executed_activation_is_zero(fn):
    """On [-5, 5] (no float64 underflow to 0 there) the executed activation is 0 inside its zero pieces and nowhere
    else but at most one point (a root, or a piece's closed end)."""
    x = torch.linspace(-5, 5, 10001, dtype=torch.float64)
    zero = act(x, fn) == 0
    inside = torch.zeros_like(x, dtype=torch.bool)
    for lo, hi in ACTIVATIONS[fn].zero_pieces:
        inside |= (x > lo) & (x < hi)
    assert bool(zero[inside].all()) and int(zero[~inside].sum()) <= 1
